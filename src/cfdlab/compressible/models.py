"""Registered 2D and 3D compressible Euler and Navier-Stokes models: one final class per registry row.

Discretization
    Each model delegates to an injected ``FiniteVolumeND`` (cell averages ``u`` of shape ``(n_0, ..., n_{D-1},
    D + 2)`` of ``(rho, m_1..m_D, E)``; ``du/dt = -sum_d (G^d_{k+1} - G^d_k)/dx_d`` with ``G^d`` the HLLC flux of
    the MUSCL van Leer face states minus the viscous face flux of NS rows). The final classes fix only the
    registry ``metadata`` and the ``CompressibleComponents`` that ``AbstractCompressibleModel.__check_init__``
    enforces on the injected scheme. Time integration is SSPRK3 through ``cfdlab.time.integrate``.

Design order
    ``space_order = 2`` (MUSCL with the van Leer limiter on smooth data away from extrema, and the midpoint rule
    of the face flux); ``time_order = 3`` (SSPRK3, Shu and Osher 1988).

AD modes
    Every row declares ``jvp`` only (the limiter and the HLLC wave-speed switches are piecewise smooth; contract
    section 11). Reverse-mode tests go through ``cfdlab.registry.admodes.require_ad_mode``.

Invariants
    Generated claims follow the contract section 14.4 remedy (amendment 19): the 2D Euler row claims
    ``conservation``, ``translation``, ``free_stream`` and ``rotation_reflection``; the Zhang-Shu row claims
    ``positivity`` only; the other three rows claim none. Every dropped claim is still checked on all five rows by
    a test that selects rows by key (listed in each class docstring). Models expose ``positive_parts``
    (``PositivityModel``) and ``symmetry_actions`` (``SymmetricModel``): an action of the grid symmetry group is
    offered only if the boundary data are invariant under it (every side maps to a side with the same rule, and
    every far-field and wall velocity is invariant under the action's velocity map; amendment 12 rule (a)).

Limitations
    ``metadata`` is a class variable, so a row is a class (IC-2 not adopted); ``implicit_rhs`` is zero;
    ``StretchedGrid`` models offer no symmetry action; ``StateGhost`` and ``Split`` sides are never treated as
    invariant (their data are functions of position), so a grid with such a side offers no action.

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed. doi:10.1007/b79761
- van Leer, B. (1979). Towards the ultimate conservative difference scheme V. J. Comput. Phys. 32, 101-136.
  doi:10.1016/0021-9991(79)90145-1
- Toro, E. F., Spruce, M. and Speares, W. (1994). Restoration of the contact surface in the HLL-Riemann solver.
  Shock Waves 4, 25-34. doi:10.1007/BF01414629
- Batten, P., Clarke, N., Lambert, C. and Causon, D. M. (1997). On the choice of wavespeeds for the HLLC Riemann
  solver. SIAM J. Sci. Comput. 18, 1553-1570. doi:10.1137/S1064827593260140
- Shu, C.-W. and Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing
  schemes. J. Comput. Phys. 77, 439-471. doi:10.1016/0021-9991(88)90177-5
- Zhang, X. and Shu, C.-W. (2010). On positivity-preserving high order discontinuous Galerkin schemes for
  compressible Euler equations on rectangular meshes. J. Comput. Phys. 229, 8918-8934.
  doi:10.1016/j.jcp.2010.08.016
- Schlichting, H. and Gersten, K. (2017). Boundary-Layer Theory, 9th ed. doi:10.1007/978-3-662-52919-5
"""

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Literal

import equinox as eqx
import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.bc.ghost import Extrapolate, Periodic
from cfdlab.compressible.bc import FarField, GasSideRule, NoSlipWall, SlipWall
from cfdlab.compressible.eos import conserved_to_primitive
from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D
from cfdlab.compressible.semidiscrete import FiniteVolumeND
from cfdlab.core.interfaces import AbstractModel, ADMode, Params, SolverMetadata
from cfdlab.fv.reconstruction.constant import AbstractReconstruction
from cfdlab.fv.reconstruction.limiters import AbstractLimiter, VanLeer
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import HLLC, AbstractNumericalFlux
from cfdlab.grids.uniform import UniformGrid

# No `from __future__ import annotations`: Equinox reads AbstractVar / AbstractClassVar from evaluated
# annotations (contract section 2.1).
if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = [
    "COMPRESSIBLE_MODELS",
    "AbstractCompressibleModel",
    "CompressibleComponents",
    "Euler2DHLLCMUSCLVanLeer",
    "Euler2DHLLCMUSCLVanLeerZS",
    "Euler3DHLLCMUSCLVanLeer",
    "NS2DHLLCMUSCLVanLeer",
    "NS3DHLLCMUSCLVanLeer",
]

_U = Float[Array, "*n ncomp"]
_Action = Callable[[_U], _U]
_Side = tuple[int, int]  # (axis, side) with side 0 = low, 1 = high
_VMap = Callable[[tuple[float, ...]], tuple[float, ...]]


@dataclasses.dataclass(frozen=True, slots=True)
class CompressibleComponents:
    """Final. Component specification of one compressible row (plain data).

    Parameters
    ----------
    ndim : int
        Grid dimension (2 or 3); the sweep law is ``EulerSweep2D`` or ``EulerSweep3D`` accordingly.
    reconstruction : type
        Reconstruction class.
    limiter : type or None
        Limiter class of a ``MUSCL`` reconstruction (``None``: not checked).
    flux : type
        Numerical flux class.
    variables : {"conservative", "primitive"}
        Reconstructed variables.
    viscous : bool
        Navier-Stokes row (``ViscousFlux`` present).
    positivity : bool
        Zhang-Shu limiter present.
    """

    ndim: int
    reconstruction: type[AbstractReconstruction]
    limiter: type[AbstractLimiter] | None
    flux: type[AbstractNumericalFlux]
    variables: Literal["conservative", "primitive"]
    viscous: bool
    positivity: bool


def _mismatches(c: CompressibleComponents, scheme: FiniteVolumeND) -> list[str]:
    """Return the components of ``scheme`` that differ from ``c`` (empty if it matches)."""
    out: list[str] = []
    law = EulerSweep2D if c.ndim == 2 else EulerSweep3D
    if scheme.grid.ndim != c.ndim:
        out.append(f"dimension {scheme.grid.ndim} != {c.ndim}")
    if type(scheme.law) is not law:
        out.append(f"law {type(scheme.law).__name__} != {law.__name__}")
    recon = scheme.reconstruction
    if type(recon) is not c.reconstruction:
        out.append(f"reconstruction {type(recon).__name__} != {c.reconstruction.__name__}")
    elif c.limiter is not None:
        lim = recon.limiter if isinstance(recon, MUSCL) else None
        if type(lim) is not c.limiter:
            out.append(f"limiter {type(lim).__name__} != {c.limiter.__name__}")
    if type(scheme.flux) is not c.flux:
        out.append(f"flux {type(scheme.flux).__name__} != {c.flux.__name__}")
    if scheme.variables != c.variables:
        out.append(f"variables {scheme.variables!r} != {c.variables!r}")
    if (scheme.viscous is not None) != c.viscous:
        out.append(f"viscous {scheme.viscous is not None} != {c.viscous}")
    if (scheme.positivity is not None) != c.positivity:
        out.append(f"positivity {scheme.positivity is not None} != {c.positivity}")
    return out


def _reflect_v(d: int) -> _VMap:
    return lambda v: tuple(-x if k == d else x for k, x in enumerate(v))


def _rotate_v(a: int, b: int) -> _VMap:
    return lambda v: tuple(-v[b] if k == a else v[a] if k == b else x for k, x in enumerate(v))


def _swap_v(a: int, b: int) -> _VMap:
    return lambda v: tuple(v[b] if k == a else v[a] if k == b else x for k, x in enumerate(v))


def _velocity_invariant(rule: GasSideRule, vmap: _VMap, dim: int) -> bool:
    """Return whether the side data of ``rule`` are invariant under the action's velocity map (amendment 12 (a))."""
    if isinstance(rule, Periodic | Extrapolate | SlipWall):
        return True
    if isinstance(rule, NoSlipWall):
        return len(rule.velocity) == dim and vmap(rule.velocity) == rule.velocity
    if isinstance(rule, FarField):
        v = rule.state[1:-1]
        return len(v) == dim and vmap(v) == v
    return False  # StateGhost, Split: position-dependent data, never treated as invariant


def _offered(rules: tuple[tuple[GasSideRule, GasSideRule], ...], image: Callable[[_Side], _Side], vmap: _VMap) -> bool:
    """Return whether every side maps to a side with the same rule and every rule is invariant under ``vmap``."""
    dim = len(rules)
    for d in range(dim):
        for s in (0, 1):
            e, t = image((d, s))
            rule = rules[d][s]
            if eqx.tree_equal(rule, rules[e][t]) is not True or not _velocity_invariant(rule, vmap, dim):
                return False
    return True


def _reflect(d: int) -> _Action:
    def act(u: _U) -> _U:
        v = jnp.flip(u, axis=d)
        return v.at[..., 1 + d].set(-v[..., 1 + d])

    return act


def _rotate(a: int, b: int) -> _Action:
    def act(u: _U) -> _U:
        v = jnp.rot90(u, k=1, axes=(a, b))
        ma, mb = v[..., 1 + a], v[..., 1 + b]
        return v.at[..., 1 + a].set(-mb).at[..., 1 + b].set(ma)

    return act


def _swap(a: int, b: int) -> _Action:
    def act(u: _U) -> _U:
        v = jnp.swapaxes(u, a, b)
        ma, mb = v[..., 1 + a], v[..., 1 + b]
        return v.at[..., 1 + a].set(mb).at[..., 1 + b].set(ma)

    return act


def _reflect_image(d: int) -> Callable[[_Side], _Side]:
    return lambda q: (q[0], 1 - q[1]) if q[0] == d else q


def _rotate_image(a: int, b: int) -> Callable[[_Side], _Side]:
    # rot90 over axes (a, b): new[.., i_a, i_b, ..] = old[.., i_b, n - 1 - i_a, ..], so the low and high sides of
    # axis a go to those of axis b, and the low (high) side of axis b goes to the high (low) side of axis a.
    def image(q: _Side) -> _Side:
        if q[0] == a:
            return (b, q[1])
        if q[0] == b:
            return (a, 1 - q[1])
        return q

    return image


def _swap_image(a: int, b: int) -> Callable[[_Side], _Side]:
    return lambda q: (b, q[1]) if q[0] == a else (a, q[1]) if q[0] == b else q


class AbstractCompressibleModel(AbstractModel[_U]):
    """Compressible model delegating every ``AbstractModel`` method to an injected ``FiniteVolumeND``.

    Abstract: ``metadata``, ``components`` and ``scheme`` are left to the final row classes, which add no method.

    Raises
    ------
    ValueError
        If the scheme's dimension, law (``EulerSweep2D`` or ``EulerSweep3D`` by ``ndim``), reconstruction or
        limiter class, flux class, variables, viscous on/off or positivity on/off differ from ``components``.
    """

    scheme: AbstractVar[FiniteVolumeND]
    components: AbstractClassVar[CompressibleComponents]

    def __check_init__(self) -> None:
        """Reject a scheme whose components differ from the row's ``components`` (contract section 2.3)."""
        bad = _mismatches(self.components, self.scheme)
        if bad:
            raise ValueError(f"{type(self).__name__}: scheme does not match the row components: {'; '.join(bad)}")

    def explicit_rhs(self, s: _U, t: ScalarLike, params: Params) -> _U:
        """Return ``scheme.rhs(s, t, params)``, the conservative semi-discrete operator."""
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s: _U, t: ScalarLike, params: Params) -> _U:
        """Return zeros (no implicit part)."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: _U, params: Params) -> Scalar:
        """Return ``1 / scheme.rate(s)``, the ``cfl = 1`` step of contract section 2.2."""
        return 1.0 / self.scheme.rate(s)

    def conserved_totals(self, s: _U) -> Float[Array, " n_cons"]:
        """Return ``scheme.totals(s)``, the volume-weighted totals of the ``D + 2`` conserved variables."""
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        """Return ``scheme.ops_per_step()`` (contract section 2.2)."""
        return self.scheme.ops_per_step()

    def positive_parts(self, s: _U) -> Float[Array, "*n 2"]:
        """Return ``(rho, p)`` per cell (``PositivityModel``)."""
        return self.scheme.law.positive_parts(s)

    def primitive(self, s: _U) -> _U:
        """Return the primitive variables ``(rho, v_1..v_D, p)``."""
        return conserved_to_primitive(self.scheme.law.eos, s)

    def symmetry_actions(self) -> tuple[tuple[str, _Action], ...]:
        """Return the grid symmetries the scheme commutes with (``SymmetricModel``).

        Returns
        -------
        tuple of (str, callable)
            ``reflect{d}``, then ``rotate{a}{b}`` and ``swap{a}{b}`` (2D: ``(0, 1)``; 3D: ``rotate01``,
            ``rotate12``, ``swap02``), each offered only if the boundary data are invariant under it; ``()`` on a
            ``StretchedGrid``.

        Notes
        -----
        Amendment 12 rule (a): for every side of every axis, the rule equals the rule of its image side, and every
        ``FarField`` and ``NoSlipWall`` velocity is invariant under the velocity map (``reflect{d}``: ``v_d ->
        -v_d``; ``rotate{a}{b}``: ``(v_a, v_b) -> (-v_b, v_a)``; ``swap{a}{b}``: ``v_a <-> v_b``), on the moved
        axes and the others alike. Rotations and swaps also need equal cell counts and extents on ``a`` and ``b``.
        On the state: ``reflect{d}`` is ``flip(u, d)`` with ``m_d -> -m_d``; ``rotate{a}{b}`` is ``rot90(u, 1,
        (a, b))`` with ``(m_a, m_b) -> (-m_b, m_a)``; ``swap{a}{b}`` is ``swapaxes(u, a, b)`` with ``m_a <-> m_b``.
        All are exact (index permutations and sign flips).
        """
        grid = self.scheme.grid
        if not isinstance(grid, UniformGrid):
            return ()
        rules = self.scheme.bc.rules
        dim = grid.ndim
        out: list[tuple[str, _Action]] = [
            (f"reflect{d}", _reflect(d)) for d in range(dim) if _offered(rules, _reflect_image(d), _reflect_v(d))
        ]
        pairs = ((0, 1, "rotate"), (0, 1, "swap")) if dim == 2 else ((0, 1, "rotate"), (1, 2, "rotate"), (0, 2, "swap"))
        for a, b, kind in pairs:
            if grid.shape[a] != grid.shape[b]:
                continue
            if grid.upper[a] - grid.lower[a] != grid.upper[b] - grid.lower[b]:
                continue
            if kind == "rotate" and _offered(rules, _rotate_image(a, b), _rotate_v(a, b)):
                out.append((f"rotate{a}{b}", _rotate(a, b)))
            if kind == "swap" and _offered(rules, _swap_image(a, b), _swap_v(a, b)):
                out.append((f"swap{a}{b}", _swap(a, b)))
        return tuple(out)


_COMMON_REFS = (
    "10.1007/b79761",
    "10.1016/0021-9991(79)90145-1",
    "10.1007/BF01414629",
    "10.1137/S1064827593260140",
    "10.1016/0021-9991(88)90177-5",
)
_ZHANG_SHU = "10.1016/j.jcp.2010.08.016"
_SCHLICHTING = "10.1007/978-3-662-52919-5"
_JVP: frozenset[ADMode] = frozenset({"jvp"})
_CLAIMS = ("conservation", "translation", "free_stream", "rotation_reflection")
# Generated claims per row follow the contract section 14.4 remedy (amendment 19): row 1 keeps _CLAIMS, row 2
# keeps positivity only, rows 3 to 5 claim none; each dropped claim stays gated by a by-key test (docstrings).


def _metadata(key: str, equations: str, *, refs: tuple[str, ...] = (), claims: tuple[str, ...] = ()) -> SolverMetadata:
    return SolverMetadata(
        key=key,
        family="fv",
        equations=equations,
        ad_modes=_JVP,
        space_order=2,
        time_order=3,
        invariants=frozenset(claims),
        dtypes_verified=frozenset({"float64"}),
        references=(*_COMMON_REFS, *refs),
    )


def _components(
    ndim: int, variables: Literal["conservative", "primitive"], *, viscous: bool, positivity: bool
) -> CompressibleComponents:
    return CompressibleComponents(ndim, MUSCL, VanLeer, HLLC, variables, viscous, positivity)


class Euler2DHLLCMUSCLVanLeer(AbstractCompressibleModel):
    """Final. 2D Euler: MUSCL van Leer on primitive variables, HLLC, SSPRK3.

    Claims conservation, translation, free_stream and rotation_reflection.
    Generated claims follow contract section 14.4 (amendment 19); none dropped.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3", "euler2d", claims=_CLAIMS
    )
    components: ClassVar[CompressibleComponents] = _components(2, "primitive", viscous=False, positivity=False)
    scheme: FiniteVolumeND


class Euler2DHLLCMUSCLVanLeerZS(AbstractCompressibleModel):
    """Final. 2D Euler: MUSCL van Leer on conservative variables with the Zhang-Shu limiter, HLLC, SSPRK3.

    Claims positivity only.
    Generated claims follow contract section 14.4 (amendment 19).
    Dropped claims and the by-key tests that check them:

    - conservation: P04-C05 tests/invariants/test_conservation.py ``test_conservation_compressible_smoke`` and
      ``test_conservation_compressible_discontinuous``.
    - translation: tests/unit/compressible/test_models.py ``test_translation_compressible``.
    - free_stream: P04-C03 tests/invariants/test_free_stream.py ``test_free_stream_compressible_farfield`` and
      ``test_free_stream_compressible_transmissive``.
    - rotation_reflection: P04-C04 tests/invariants/test_symmetry.py ``test_symmetry_compressible_smoke`` and
      ``test_symmetry_compressible_discontinuous``.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3", "euler2d", refs=(_ZHANG_SHU,), claims=("positivity",)
    )
    components: ClassVar[CompressibleComponents] = _components(2, "conservative", viscous=False, positivity=True)
    scheme: FiniteVolumeND


class Euler3DHLLCMUSCLVanLeer(AbstractCompressibleModel):
    """Final. 3D Euler: MUSCL van Leer on primitive variables, HLLC, SSPRK3.

    Claims no generated invariant.
    Generated claims follow contract section 14.4 (amendment 19).
    Dropped claims and the by-key tests that check them:

    - conservation: P04-C05 tests/invariants/test_conservation.py ``test_conservation_compressible_smoke`` and
      ``test_conservation_compressible_discontinuous``.
    - translation: tests/unit/compressible/test_models.py ``test_translation_compressible``.
    - free_stream: P04-C03 tests/invariants/test_free_stream.py ``test_free_stream_compressible_farfield`` and
      ``test_free_stream_compressible_transmissive``.
    - rotation_reflection: P04-C04 tests/invariants/test_symmetry.py ``test_symmetry_compressible_smoke`` and
      ``test_symmetry_compressible_discontinuous``.
    """

    metadata: ClassVar[SolverMetadata] = _metadata("fv3d.compressible.euler.hllc.muscl_vanleer.ssprk3", "euler3d")
    components: ClassVar[CompressibleComponents] = _components(3, "primitive", viscous=False, positivity=False)
    scheme: FiniteVolumeND


class NS2DHLLCMUSCLVanLeer(AbstractCompressibleModel):
    """Final. 2D compressible Navier-Stokes: MUSCL van Leer on primitive variables, HLLC, SSPRK3.

    Claims no generated invariant.
    Generated claims follow contract section 14.4 (amendment 19).
    Dropped claims and the by-key tests that check them:

    - conservation: P04-C05 tests/invariants/test_conservation.py ``test_conservation_compressible_smoke`` and
      ``test_conservation_compressible_discontinuous``.
    - translation: tests/unit/compressible/test_models.py ``test_translation_compressible``.
    - free_stream: P04-C03 tests/invariants/test_free_stream.py ``test_free_stream_compressible_farfield`` and
      ``test_free_stream_compressible_transmissive``.
    - rotation_reflection: P04-C04 tests/invariants/test_symmetry.py ``test_symmetry_compressible_smoke``.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3", "cns2d", refs=(_SCHLICHTING,)
    )
    components: ClassVar[CompressibleComponents] = _components(2, "primitive", viscous=True, positivity=False)
    scheme: FiniteVolumeND


class NS3DHLLCMUSCLVanLeer(AbstractCompressibleModel):
    """Final. 3D compressible Navier-Stokes: MUSCL van Leer on primitive variables, HLLC, SSPRK3.

    Claims no generated invariant.
    Generated claims follow contract section 14.4 (amendment 19).
    Dropped claims and the by-key tests that check them:

    - conservation: P04-C05 tests/invariants/test_conservation.py ``test_conservation_compressible_smoke`` and
      ``test_conservation_compressible_discontinuous``.
    - translation: tests/unit/compressible/test_models.py ``test_translation_compressible``.
    - free_stream: P04-C03 tests/invariants/test_free_stream.py ``test_free_stream_compressible_farfield`` and
      ``test_free_stream_compressible_transmissive``.
    - rotation_reflection: P04-C04 tests/invariants/test_symmetry.py ``test_symmetry_compressible_smoke``.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3", "cns3d", refs=(_SCHLICHTING,)
    )
    components: ClassVar[CompressibleComponents] = _components(3, "primitive", viscous=True, positivity=False)
    scheme: FiniteVolumeND


COMPRESSIBLE_MODELS: tuple[type[AbstractCompressibleModel], ...] = (
    Euler2DHLLCMUSCLVanLeer,
    Euler2DHLLCMUSCLVanLeerZS,
    Euler3DHLLCMUSCLVanLeer,
    NS2DHLLCMUSCLVanLeer,
    NS3DHLLCMUSCLVanLeer,
)

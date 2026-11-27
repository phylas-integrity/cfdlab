"""Lattice Boltzmann models: the abstract collide-stream-boundary model and its fixed-step stepper.

Discretization: the state is the population array ``f`` of shape ``(*shape, q)`` on a box of ``shape`` nodes in
lattice units (node spacing 1, time step 1, ``c_s^2 = 1/3``). One lattice step is

``F = force_field(params)``, ``f* = collision(f, F)``, ``g = stream(f*)``, then ``g = b.apply(lat, f*, g, t,
params)`` for every boundary ``b`` in tuple order (periodic on every axis without boundaries).

For the ``AbstractModel`` interface the step is written as a semi-discrete system whose forward Euler step with
``dt = 1`` is the lattice step: ``explicit_rhs(s) = lattice_step(s) - s``, ``implicit_rhs = 0`` and
``max_stable_dt = 1``. ``LatticeBoltzmannStep`` applies ``lattice_step`` directly (no rounding of ``s + (G(s) -
s)``) and rejects a concrete ``dt != 1``.

Design order: second order in space and time for the Navier-Stokes limit (Chapman-Enskog, ``nu = c_s^2 (tau -
1/2)``; halfway bounce-back places a wall at second order), hence ``LatticeBoltzmannStep.order = 2``.

AD modes: pure ``jnp`` (collision, ``jnp.roll`` streaming, ``where`` and gathers at the boundaries), differentiable
in forward and reverse mode with respect to ``f`` and an array-valued force in ``params``.

Invariants: ``conserved_totals`` returns ``(sum f, sum f c_0, ..., sum f c_{d-1})`` on a periodic box, ``(sum
f,)`` when every boundary is a halfway bounce-back wall (mass is conserved exactly for walls at rest and tangential
wall velocities) and an empty array with any Zou-He face; momentum is conserved only without a force. On a periodic
box with equal extents ``symmetry_actions`` returns the axis transpositions and the reflection of axis 0, each
permuting the grid axes and the populations by the velocity map (lookup by velocity vector, never a hand-written
index); the lattice step commutes with them because the velocity sets and collisions are isotropic.

Limitations: lattice units only (the case builders map physical problems); ``dt`` is fixed to 1 and a traced ``dt``
cannot be checked; a force in ``params`` breaks momentum conservation and is assumed invariant under the symmetry
actions (it is not inspected by ``symmetry_actions``); boundary values are static.

Rows: nine final classes, one per registry row (contract docs/design/phase-08.md sections 3.6 and 4): D2Q9 with
BGK, TRT, MRT and KBC; D3Q19 with BGK and TRT; D3Q27 with BGK, TRT and KBC. Each fixes ``metadata``,
``row_lattice`` and ``row_collision`` and adds no method; every row has ``equations = "lbm_ns"``, design orders 2
and 2, AD modes ``jvp``, ``vjp_unrolled``, ``vjp_checkpointed`` (none for the two KBC rows, Phase 08 contract
open question 6 pre-registered fallback: the Phase 11 Taylor sweep measured slopes 0.985 and 1.346, a floor
failure at the fixed ``h0``) and the claims ``conservation``, ``translation`` and ``rotation_reflection`` on its
unforced periodic smoke case (``cfdlab.lbm.cases``).

References
----------
- Qian, Y. H., d'Humieres, D. and Lallemand, P. (1992). Lattice BGK models for Navier-Stokes equation. Europhys.
  Lett. 17, 479-484. doi:10.1209/0295-5075/17/6/001
- Chen, S. and Doolen, G. D. (1998). Lattice Boltzmann method for fluid flows. Annu. Rev. Fluid Mech. 30, 329-364.
  doi:10.1146/annurev.fluid.30.1.329
- Guo, Z., Zheng, C. and Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice Boltzmann
  method. Phys. Rev. E 65, 046308. doi:10.1103/PhysRevE.65.046308
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
- Bhatnagar, P. L., Gross, E. P. and Krook, M. (1954). A model for collision processes in gases. Phys. Rev. 94,
  511-525. doi:10.1103/PhysRev.94.511
- Ginzburg, I., Verhaeghe, F. and d'Humieres, D. (2008). Two-relaxation-time lattice Boltzmann scheme: about
  parametrization, velocity, pressure and mixed boundary conditions. Commun. Comput. Phys. 3, 427-478.
  doi:10.4208/cicp.2008.v3.p427
- Lallemand, P. and Luo, L.-S. (2000). Theory of the lattice Boltzmann method: dispersion, dissipation, isotropy,
  Galilean invariance, and stability. Phys. Rev. E 61, 6546-6562. doi:10.1103/PhysRevE.61.6546
- Karlin, I. V., Bosch, F. and Chikatamarla, S. S. (2014). Gibbs' principle for the lattice-kinetic theory of fluid
  dynamics. Phys. Rev. E 90, 031302(R). doi:10.1103/PhysRevE.90.031302
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from equinox import AbstractVar
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, ADMode, Params, SolverMetadata
from cfdlab.lbm.boundaries import AbstractLatticeBoundary, HalfwayBounceBack, ZouHeVelocity
from cfdlab.lbm.collision import BGK, KBC, MRT, TRT, AbstractCollision
from cfdlab.lbm.forcing import force_field
from cfdlab.lbm.lattices import Lattice, macroscopic
from cfdlab.lbm.streaming import stream

# No `from __future__ import annotations`: Equinox reads AbstractVar / AbstractClassVar from evaluated
# annotations (contract section 2.1).
if TYPE_CHECKING:
    from typing import ClassVar as AbstractClassVar
else:
    from equinox import AbstractClassVar

__all__ = [
    "LBMD2Q9BGK",
    "LBMD2Q9KBC",
    "LBMD2Q9MRT",
    "LBMD2Q9TRT",
    "LBMD3Q19BGK",
    "LBMD3Q19TRT",
    "LBMD3Q27BGK",
    "LBMD3Q27KBC",
    "LBMD3Q27TRT",
    "AbstractLatticeBoltzmannModel",
    "LatticeBoltzmannStep",
]

Pop = Float[Array, "*grid q"]
Vec = Float[Array, "*grid d"]
Action = Callable[[Pop], Pop]

# 3D axis permutations, named by the permutation tuple (the 2D swap is named transpose01, contract section 3.6).
_TRANSPOSES_3D = (("transpose102", (1, 0, 2)), ("transpose021", (0, 2, 1)), ("transpose120", (1, 2, 0)))


def _transpose_action(lat: Lattice, perm: tuple[int, ...]) -> Action:
    """Return ``f -> transpose(f, (*perm, d))[..., idx]`` with ``c_{idx[j]}[perm[k]] = c_j[k]``.

    The new grid axis ``k`` is the old axis ``perm[k]`` (``x'_k = x_{perm[k]}``), and a velocity maps the same way,
    so the new population ``j`` at ``x'`` is the old population ``i`` at ``x`` with ``c_i[perm[k]] = c_j[k]``.
    """
    idx: list[int] = []
    for cj in lat.velocities:
        ci = [0] * lat.d
        for k, p in enumerate(perm):
            ci[p] = cj[k]
        idx.append(lat.index(tuple(ci)))
    gather = np.asarray(idx)
    axes = (*perm, lat.d)

    def act(f: Pop) -> Pop:
        return jnp.transpose(f, axes)[..., gather]

    return act


def _reflect0_action(lat: Lattice) -> Action:
    """Return ``f -> flip(f, 0)[..., idx]`` with ``c_{idx[j]} = c_j`` with its axis-0 component negated."""
    gather = np.asarray([lat.index((-cj[0], *cj[1:])) for cj in lat.velocities])

    def act(f: Pop) -> Pop:
        return jnp.flip(f, axis=0)[..., gather]

    return act


def _check_concrete_dt(dt: ScalarLike) -> None:
    """Raise unless a concrete Python or NumPy ``dt`` equals 1; a JAX array (possibly traced) is not checked."""
    if isinstance(dt, (int, float)):
        value = float(dt)
    elif isinstance(dt, (np.generic, np.ndarray)) and np.ndim(dt) == 0:
        value = float(np.asarray(dt, dtype=np.float64))
    else:
        return
    if value != 1.0:
        raise ValueError(f"LatticeBoltzmannStep: dt must be 1 (lattice units), got {value}")


class AbstractLatticeBoltzmannModel(AbstractModel[Float[Array, "*grid q"]]):
    """Abstract. Collide-stream-boundary lattice Boltzmann model; every method is concrete.

    The final row classes fix ``metadata``, ``row_lattice`` (a lattice name) and ``row_collision`` (a collision
    class) and declare the fields; they add no method.

    Attributes
    ----------
    lattice : Lattice
        Velocity set.
    collision : AbstractCollision
        Node-local collision on the same lattice.
    shape : tuple of int
        Grid shape ``(n_0, ..., n_{d-1})``, every entry ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries applied after streaming in tuple order; ``()`` for a periodic box.

    Raises
    ------
    ValueError
        If ``len(shape) != lattice.d`` or an entry is ``< 2``; ``collision.lattice != lattice``; two boundaries share
        an ``(axis, side)``; an axis has a single bounce-back wall and nothing opposite (a periodic axis with one
        wall); a boundary axis is out of range or a boundary vector does not have length ``d``; the lattice name or
        the collision class is not the row's.

    Notes
    -----
    A Zou-He face without a boundary on the opposite side is an open channel and is accepted. ``ops_per_step =
    prod(shape) ops_per_node + 8 q sum_b prod(shape) / n_{axis(b)}`` (the collision plus the boundary layers).
    """

    lattice: AbstractVar[Lattice]
    collision: AbstractVar[AbstractCollision]
    shape: AbstractVar[tuple[int, ...]]
    boundaries: AbstractVar[tuple[AbstractLatticeBoundary, ...]]
    row_lattice: AbstractClassVar[str]
    row_collision: AbstractClassVar[type]

    def __check_init__(self) -> None:
        """Validate the shape, the collision lattice, the boundary set and the row's lattice and collision."""
        name, lat = type(self).__name__, self.lattice
        if lat.name != self.row_lattice:
            raise ValueError(f"{name}: lattice {lat.name} is not the row's lattice {self.row_lattice}")
        if type(self.collision) is not self.row_collision:
            got = type(self.collision).__name__
            raise ValueError(f"{name}: collision {got} is not the row's collision {self.row_collision.__name__}")
        if self.collision.lattice != lat:
            raise ValueError(f"{name}: collision.lattice {self.collision.lattice.name} is not the lattice {lat.name}")
        if len(self.shape) != lat.d:
            raise ValueError(f"{name}: shape {self.shape} must have d = {lat.d} entries ({lat.name})")
        if any(n < 2 for n in self.shape):
            raise ValueError(f"{name}: every shape entry must be >= 2, got {self.shape}")
        faces = [(b.axis, b.side) for b in self.boundaries]
        if len(set(faces)) != len(faces):
            raise ValueError(f"{name}: boundaries share a face (axis, side): {faces}")
        for b in self.boundaries:
            b.incoming(lat)  # raises ValueError for an axis out of range
            vec = b.wall_velocity if isinstance(b, HalfwayBounceBack) else ()
            vec = b.velocity if isinstance(b, ZouHeVelocity) else vec
            if vec and len(vec) != lat.d:
                raise ValueError(f"{name}: boundary velocity {vec} must have length d = {lat.d}")
        for axis in range(lat.d):
            on_axis = [b for b in self.boundaries if b.axis == axis]
            if len(on_axis) == 1 and isinstance(on_axis[0], HalfwayBounceBack):
                raise ValueError(
                    f"{name}: boundaries put a single wall on the periodic axis {axis}; add the opposite face"
                )

    def lattice_step(self, f: Pop, t: ScalarLike, params: Params) -> Pop:
        """Return one collide-stream-boundary step ``G(f)``.

        Parameters
        ----------
        f : Array of shape ``(*shape, q)``
            Populations at ``t``.
        t : ScalarLike
            Time (passed to the boundaries).
        params : PyTree
            Parameters; the optional key ``"force"`` holds the body force (see ``force_field``).

        Returns
        -------
        Array of shape ``(*shape, q)``
            Populations at ``t + 1``, in the dtype of ``f``.

        Raises
        ------
        ValueError
            From the collision (KBC with a force) or ``force_field`` (a force of the wrong shape).
        """
        lat = self.lattice
        force = force_field(params, self.shape, lat.d, f.dtype)
        f_post = self.collision(f, force)
        g = stream(lat, f_post)
        for b in self.boundaries:
            g = b.apply(lat, f_post, g, t, params)
        return g

    def explicit_rhs(self, s: Pop, t: ScalarLike, params: Params) -> Pop:
        """Return ``lattice_step(s) - s``, so that forward Euler with ``dt = 1`` is the lattice step.

        Parameters
        ----------
        s : Array of shape ``(*shape, q)``
            Populations.
        t : ScalarLike
            Time.
        params : PyTree
            Parameters.

        Returns
        -------
        Array of shape ``(*shape, q)``
            ``G(s) - s``.
        """
        return self.lattice_step(s, t, params) - s

    def implicit_rhs(self, s: Pop, t: ScalarLike, params: Params) -> Pop:
        """Return zeros (no implicit part).

        Parameters
        ----------
        s : Array of shape ``(*shape, q)``
            Populations.
        t : ScalarLike
            Time.
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape ``(*shape, q)``
            ``zeros_like(s)``.
        """
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Pop, params: Params) -> Scalar:
        """Return 1, the lattice time step (lattice units; stability is set by ``tau`` and the Mach number).

        Parameters
        ----------
        s : Array of shape ``(*shape, q)``
            Populations.
        params : PyTree
            Unused.

        Returns
        -------
        Scalar
            ``1`` in the dtype of ``s``.
        """
        return jnp.asarray(1.0, dtype=s.dtype)

    def conserved_totals(self, s: Pop) -> Float[Array, " n_cons"]:
        """Return the conserved totals of the boundary configuration.

        Parameters
        ----------
        s : Array of shape ``(*shape, q)``
            Populations.

        Returns
        -------
        Array of shape ``(n_cons,)``
            ``(sum f, sum f c_0, ..., sum f c_{d-1})`` without boundaries (``n_cons = d + 1``), ``(sum f,)`` when
            every boundary is a ``HalfwayBounceBack`` wall, empty with any Zou-He face; in the dtype of ``s``.

        Notes
        -----
        Momentum is conserved only without a force in ``params``; the claims cover the unforced smoke cases.
        """
        flat = jnp.reshape(s, (-1, self.lattice.q))
        mass = jnp.sum(flat)[None]
        if not self.boundaries:
            momentum = jnp.sum(flat @ self.lattice.c(s.dtype), axis=0)
            return jnp.concatenate([mass, momentum])
        if all(isinstance(b, HalfwayBounceBack) for b in self.boundaries):
            return mass
        return jnp.zeros((0,), dtype=s.dtype)

    def ops_per_step(self) -> int:
        """Return ``prod(shape) ops_per_node + 8 q sum_b prod(shape) / n_{axis(b)}`` (round-off ``n_ops``).

        Returns
        -------
        int
            Operation count of one lattice step.
        """
        n = math.prod(self.shape)
        layers = sum(n // self.shape[b.axis] for b in self.boundaries)
        return n * self.collision.ops_per_node() + 8 * self.lattice.q * layers

    def velocity(self, f: Pop, params: Params) -> Vec:
        """Return the macroscopic velocity ``u`` with the Guo half-force shift ``rho u = sum f c + F/2``.

        Parameters
        ----------
        f : Array of shape ``(*shape, q)``
            Populations.
        params : PyTree
            Parameters; the optional key ``"force"`` holds the body force.

        Returns
        -------
        Array of shape ``(*shape, d)``
            ``macroscopic(lattice, f, force_field(params))[1]``.
        """
        force = force_field(params, self.shape, self.lattice.d, f.dtype)
        return macroscopic(self.lattice, f, force)[1]

    def symmetry_actions(self) -> tuple[tuple[str, Callable[[Pop], Pop]], ...]:
        """Return the grid symmetries the lattice step commutes with (``SymmetricModel`` protocol).

        Returns
        -------
        tuple of (str, callable)
            On a periodic box (``boundaries == ()``) with equal extents: ``transpose01`` and ``reflect0`` in 2D;
            ``transpose102``, ``transpose021``, ``transpose120`` and ``reflect0`` in 3D. Empty otherwise.

        Notes
        -----
        ``transpose<p>`` (2D ``transpose01``: ``p = (1, 0)``) maps grid axis ``k`` to old axis ``p[k]`` and population
        ``j`` to the population ``i`` with ``c_i[p[k]] = c_j[k]``; ``reflect0`` flips axis 0 (``i_0 -> n_0 - 1 -
        i_0``, the box of halfway nodes maps to itself) and negates ``c_0``. Both are index permutations, exact in
        every dtype. The step commutes with them because the weights, the equilibrium and every collision are
        invariant under signed permutations of the velocity components (for MRT and KBC the relaxed moment groups are
        closed under them). A force in ``params`` must be invariant itself; it is not inspected.
        """
        if self.boundaries or len(set(self.shape)) != 1:
            return ()
        lat = self.lattice
        named = (("transpose01", (1, 0)),) if lat.d == 2 else _TRANSPOSES_3D
        out: list[tuple[str, Action]] = [(n, _transpose_action(lat, perm)) for n, perm in named]
        out.append(("reflect0", _reflect0_action(lat)))
        return tuple(out)


def _require_lb(model: AbstractModel[Any]) -> AbstractLatticeBoltzmannModel:
    if not isinstance(model, AbstractLatticeBoltzmannModel):
        raise ValueError(
            f"LatticeBoltzmannStep: model must be an AbstractLatticeBoltzmannModel, got {type(model).__name__}"
        )
    return model


class LatticeBoltzmannStep(AbstractTimeStepper[Float[Array, "*grid q"], None]):
    """Final. The lattice Boltzmann time step ``f -> model.lattice_step(f)`` with ``dt = 1``.

    Notes
    -----
    ``order = 2``: the collide-stream scheme is second order in time in the Navier-Stokes limit (the ``tau - 1/2``
    shift of the viscosity absorbs the first-order error; Qian, d'Humieres and Lallemand 1992). A concrete Python or
    NumPy ``dt`` other than 1 raises in ``init`` and ``step``; a JAX array ``dt`` (possibly traced) is not checked.
    No static configuration.

    Examples
    --------
    >>> LatticeBoltzmannStep.order
    2
    """

    order: ClassVar[int] = 2

    def init(self, model: AbstractModel[Pop], s: Pop, t0: ScalarLike, dt: ScalarLike, params: Params) -> None:
        """Return ``None`` after checking the model and ``dt``.

        Parameters
        ----------
        model : AbstractModel
            An ``AbstractLatticeBoltzmannModel``.
        s : Array of shape ``(*shape, q)``
            Initial populations.
        t0, dt : ScalarLike
            Initial time and time step (``dt = 1``).
        params : PyTree
            Parameters.

        Returns
        -------
        None
            No stepper state.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractLatticeBoltzmannModel`` or a concrete ``dt != 1``.
        """
        _require_lb(model)
        _check_concrete_dt(dt)
        return None

    def step(
        self, model: AbstractModel[Pop], s: Pop, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[Pop, None]:
        """Advance one lattice step from ``t`` to ``t + 1``.

        Parameters
        ----------
        model : AbstractModel
            An ``AbstractLatticeBoltzmannModel``.
        s : Array of shape ``(*shape, q)``
            Populations at ``t``.
        ss : None
            Stepper state (unused).
        t, dt : ScalarLike
            Current time and time step (``dt = 1``).
        params : PyTree
            Parameters.

        Returns
        -------
        tuple of (Array, None)
            ``(model.lattice_step(s, t, params), None)``.

        Raises
        ------
        ValueError
            If ``model`` is not an ``AbstractLatticeBoltzmannModel`` or a concrete ``dt != 1``.
        """
        lb = _require_lb(model)
        _check_concrete_dt(dt)
        return lb.lattice_step(s, t, params), None


# --------------------------------------------------------------------------------------------
# registry rows (step 8): one final class per row, contract section 4
# --------------------------------------------------------------------------------------------

_COMMON_REFS = ("10.1209/0295-5075/17/6/001", "10.1007/978-3-319-44649-3")  # Qian et al. 1992; Kruger et al. 2017
_COLLISION_REFS: dict[type, str] = {
    BGK: "10.1103/PhysRev.94.511",  # Bhatnagar, Gross and Krook 1954
    TRT: "10.4208/cicp.2008.v3.p427",  # Ginzburg, Verhaeghe and d'Humieres 2008a
    MRT: "10.1103/PhysRevE.61.6546",  # Lallemand and Luo 2000
    KBC: "10.1103/PhysRevE.90.031302",  # Karlin, Bosch and Chikatamarla 2014
}
_AD_MODES: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
# Phase 08 contract open question 6 pre-registered fallback: KBC declares no AD mode (h0 is never retuned)
_NO_AD_COLLISIONS: frozenset[type] = frozenset({KBC})
_CLAIMS = frozenset({"conservation", "translation", "rotation_reflection"})


def _row_metadata(key: str, collision: type) -> SolverMetadata:
    """Build the common metadata of the Phase 08 rows (contract section 4)."""
    return SolverMetadata(
        key=key,
        family="lbm",
        equations="lbm_ns",
        ad_modes=frozenset() if collision in _NO_AD_COLLISIONS else _AD_MODES,
        space_order=2,
        time_order=2,
        invariants=_CLAIMS,
        dtypes_verified=frozenset({"float64"}),
        references=(*_COMMON_REFS, _COLLISION_REFS[collision]),
    )


class LBMD2Q9BGK(AbstractLatticeBoltzmannModel):
    """Final. D2Q9 lattice with the BGK single-relaxation-time collision; registry key ``lbm.d2q9.bgk``.

    Attributes
    ----------
    lattice : Lattice
        The ``d2q9`` velocity set.
    collision : BGK
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d2q9.bgk", BGK)
    row_lattice: ClassVar[str] = "d2q9"
    row_collision: ClassVar[type] = BGK
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD2Q9TRT(AbstractLatticeBoltzmannModel):
    """Final. D2Q9 lattice with the two-relaxation-time collision (TRT); registry key ``lbm.d2q9.trt``.

    Attributes
    ----------
    lattice : Lattice
        The ``d2q9`` velocity set.
    collision : TRT
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d2q9.trt", TRT)
    row_lattice: ClassVar[str] = "d2q9"
    row_collision: ClassVar[type] = TRT
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD2Q9MRT(AbstractLatticeBoltzmannModel):
    """Final. D2Q9 lattice with the multiple-relaxation-time collision (MRT); registry key ``lbm.d2q9.mrt``.

    Attributes
    ----------
    lattice : Lattice
        The ``d2q9`` velocity set.
    collision : MRT
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d2q9.mrt", MRT)
    row_lattice: ClassVar[str] = "d2q9"
    row_collision: ClassVar[type] = MRT
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD2Q9KBC(AbstractLatticeBoltzmannModel):
    """Final. D2Q9 lattice with the KBC entropic collision (unforced only); registry key ``lbm.d2q9.kbc``.

    Attributes
    ----------
    lattice : Lattice
        The ``d2q9`` velocity set.
    collision : KBC
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d2q9.kbc", KBC)
    row_lattice: ClassVar[str] = "d2q9"
    row_collision: ClassVar[type] = KBC
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD3Q19BGK(AbstractLatticeBoltzmannModel):
    """Final. D3Q19 lattice with the BGK single-relaxation-time collision; registry key ``lbm.d3q19.bgk``.

    Attributes
    ----------
    lattice : Lattice
        The ``d3q19`` velocity set.
    collision : BGK
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d3q19.bgk", BGK)
    row_lattice: ClassVar[str] = "d3q19"
    row_collision: ClassVar[type] = BGK
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD3Q19TRT(AbstractLatticeBoltzmannModel):
    """Final. D3Q19 lattice with the two-relaxation-time collision (TRT); registry key ``lbm.d3q19.trt``.

    Attributes
    ----------
    lattice : Lattice
        The ``d3q19`` velocity set.
    collision : TRT
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d3q19.trt", TRT)
    row_lattice: ClassVar[str] = "d3q19"
    row_collision: ClassVar[type] = TRT
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD3Q27BGK(AbstractLatticeBoltzmannModel):
    """Final. D3Q27 lattice with the BGK single-relaxation-time collision; registry key ``lbm.d3q27.bgk``.

    Attributes
    ----------
    lattice : Lattice
        The ``d3q27`` velocity set.
    collision : BGK
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d3q27.bgk", BGK)
    row_lattice: ClassVar[str] = "d3q27"
    row_collision: ClassVar[type] = BGK
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD3Q27TRT(AbstractLatticeBoltzmannModel):
    """Final. D3Q27 lattice with the two-relaxation-time collision (TRT); registry key ``lbm.d3q27.trt``.

    Attributes
    ----------
    lattice : Lattice
        The ``d3q27`` velocity set.
    collision : TRT
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d3q27.trt", TRT)
    row_lattice: ClassVar[str] = "d3q27"
    row_collision: ClassVar[type] = TRT
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD3Q27KBC(AbstractLatticeBoltzmannModel):
    """Final. D3Q27 lattice with the KBC entropic collision (unforced only); registry key ``lbm.d3q27.kbc``.

    Attributes
    ----------
    lattice : Lattice
        The ``d3q27`` velocity set.
    collision : KBC
        Collision on the same lattice.
    shape : tuple of int
        Grid shape, ``d`` entries each ``>= 2``.
    boundaries : tuple of AbstractLatticeBoundary
        Face boundaries; ``()`` for a periodic box.
    """

    metadata: ClassVar[SolverMetadata] = _row_metadata("lbm.d3q27.kbc", KBC)
    row_lattice: ClassVar[str] = "d3q27"
    row_collision: ClassVar[type] = KBC
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()

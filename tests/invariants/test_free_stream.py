"""Free-stream preservation of the Phase 04 compressible rows (P04-C03, docs/design/phase-04.md section 12).

Law: a tensor-product finite-volume update preserves a uniform state structurally. Every face flux of a uniform
state is the same ``f(u)`` and the viscous flux of a uniform state is exactly zero, so the telescoping difference
``(F_{i+1/2} - F_{i-1/2}) / dx_i`` vanishes whatever the cell widths (Thomas and Lombard 1979,
doi:10.2514/3.61273). The tests run ``CATALOG["free_stream"]`` on strongly stretched 2D and 3D grids with
``FarField`` and ``Extrapolate`` sides, so reconstruction, boundary rules and primitive maps are exercised to
round-off. The metric geometric conservation law of curvilinear or moving meshes is P7F-C06, not this file. No
reference key is used.
"""

from typing import Any

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Extrapolate
from cfdlab.compressible.bc import FarField, GasSideRule
from cfdlab.compressible.cases import SMOKE_CFL, SMOKE_GAMMA, SMOKE_GAS_CONSTANT, SMOKE_MU, fixed_dt_case
from cfdlab.compressible.eos import IdealGas, primitive_to_conserved
from cfdlab.compressible.models import AbstractCompressibleModel
from cfdlab.core.interfaces import Case, SolverEntry
from cfdlab.testing.invariants import CATALOG

pytestmark = pytest.mark.invariants

# Section 12 P04-C03 grids (cell widths 7.2e-3 to 0.142 in 2D, 1.7e-2 to 0.479 in 3D).
GRIDS = {
    2: {"shape": (24, 20), "lower": (0.0, 0.0), "upper": (1.0, 1.5), "maps": ("tanh", "sinh"), "betas": (2.0, 2.0)},
    3: {
        "shape": (12, 10, 8),
        "lower": (0.0, 0.0, 0.0),
        "upper": (1.0, 1.5, 2.0),
        "maps": ("tanh", "sinh", "tanh"),
        "betas": (2.0, 2.0, 2.0),
    },
}
# Subsonic free stream oblique to every axis (primitive rho, v_d, p).
W_INF = {2: (1.2, 0.3, -0.2, 0.9), 3: (1.2, 0.3, -0.2, 0.1, 0.9)}
N_STEPS = {2: 20, 3: 10}


def compressible_rows(**filters: Any) -> tuple[SolverEntry, ...]:
    """Rows of ``registry.select(family="fv", **filters)`` whose key contains ``.compressible.``."""
    return tuple(e for e in registry.select(family="fv", **filters) if ".compressible." in e.metadata.key)


ROWS = compressible_rows()
IDS = [e.metadata.key for e in ROWS]


def _dim(entry: SolverEntry) -> int:
    return 2 if entry.metadata.key.startswith("fv2d.") else 3


def _free_stream_case(entry: SolverEntry, rule: GasSideRule) -> Case:
    """``fixed_dt_case`` at ``cfl = 0.4`` with exactly ``N_STEPS[D]`` steps from the uniform free stream."""
    d = _dim(entry)
    viscous = ".ns." in entry.metadata.key
    model = entry.factory(
        **GRIDS[d],
        rules=tuple((rule, rule) for _ in range(d)),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
        mu=SMOKE_MU if viscous else 0.0,
    )
    assert isinstance(model, AbstractCompressibleModel)
    eos = IdealGas(SMOKE_GAMMA, SMOKE_GAS_CONSTANT)
    w = jnp.broadcast_to(jnp.asarray(W_INF[d], dtype=jnp.float64), (*GRIDS[d]["shape"], d + 2))
    state0 = primitive_to_conserved(eos, w)
    dt0 = SMOKE_CFL * float(model.max_stable_dt(state0, {}))
    # t_end = (N - 1/2) dt0 gives ceil(t_end / dt0) = N without depending on the rounding of N dt0 / dt0.
    case = fixed_dt_case(model, state0, t_end=(N_STEPS[d] - 0.5) * dt0, cfl=SMOKE_CFL)
    assert case.n_steps == N_STEPS[d]
    return case


def test_free_stream_rows_are_the_five_compressible_keys():
    """Section 9.2: the selection covers the five compressible rows (two 3D) with no invariant filter."""
    assert len(ROWS) == 5
    assert sum(_dim(e) == 3 for e in ROWS) == 2
    assert all(".compressible." in e.metadata.key for e in ROWS)


@pytest.mark.parametrize(
    "entry", [pytest.param(e, marks=pytest.mark.slow) if _dim(e) == 2 else e for e in ROWS], ids=IDS
)  # 2D rows slow: idle re-time file budget (60 s)
def test_free_stream_compressible_farfield(entry):
    """Free-stream preservation (telescoping FV difference) with the characteristic ``FarField(w_inf)`` sides.

    ``CATALOG["free_stream"]`` with ``scale = max |u_inf|`` (2.328 in 2D, 2.334 in 3D) and ``n_ops = n_steps x
    ops_per_step``. The far-field boundary state of an interior equal to the far state is the far state to
    round-off (Thompson 1987, doi:10.1016/0021-9991(87)90041-6). No reference key.
    """
    d = _dim(entry)
    case = _free_stream_case(entry, FarField(W_INF[d]))
    CATALOG["free_stream"](entry, case)


@pytest.mark.parametrize("entry", ROWS, ids=IDS)
def test_free_stream_compressible_transmissive(entry):
    """Free-stream preservation (telescoping FV difference) with transmissive ``Extrapolate`` sides.

    Zeroth-order extrapolation copies the boundary cell (Toro 2009, chapter 6), so every ghost of a uniform state
    is that state and the update vanishes to round-off. ``CATALOG["free_stream"]``, ``n_ops = n_steps x
    ops_per_step``. No reference key.
    """
    CATALOG["free_stream"](entry, _free_stream_case(entry, Extrapolate()))


# P04-C03 negative control (amendment 14). The file is append-only, so its extra imports follow here.
import dataclasses  # noqa: E402  # why: append-only file (amendment 14), imports cannot move to the top
from typing import ClassVar  # noqa: E402  # why: append-only file (amendment 14)

import numpy as np  # noqa: E402  # why: append-only file (amendment 14)
from jaxtyping import Array, Float  # noqa: E402  # why: append-only file (amendment 14)

from cfdlab.compressible.semidiscrete import FiniteVolumeND  # noqa: E402  # why: append-only file (amendment 14)
from cfdlab.core.interfaces import AbstractModel, SolverMetadata  # noqa: E402  # why: append-only file
from cfdlab.testing.invariants import run_case  # noqa: E402  # why: append-only file (amendment 14)
from cfdlab.testing.tolerances import ToleranceError, roundoff_atol  # noqa: E402  # why: append-only file
from cfdlab.time.ssp import SSPRK3  # noqa: E402  # why: append-only file (amendment 14)

NEGATIVE_CONTROL_FACTOR = 1000
EULER_2D_KEY = "fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3"


class _LocalInconsistentMetric(AbstractModel[Any]):
    """Test-local model (not a registry row): ``u_t = -sum_d n_d (G^d_{k+1}/J_{k+1} - G^d_k/J_k)``.

    ``G^d`` are the face fluxes of the Euler 2D row's ``FiniteVolumeND``; ``J_k`` is the centred node-difference
    Jacobian ``numpy.gradient(x_nodes, xi)`` at face ``k`` and ``1/n_d`` replaces the cell width. The metric sits
    inside the difference, the geometric conservation law error of Thomas and Lombard 1979
    (doi:10.2514/3.61273): a uniform state is preserved only if ``J`` is constant (a uniform grid).
    """

    metadata: ClassVar[SolverMetadata] = dataclasses.replace(
        registry.get(EULER_2D_KEY).metadata,
        key="local.euler2d.inconsistent_metric.hllc.muscl_vanleer.ssprk3",
        invariants=frozenset(),
    )
    scheme: FiniteVolumeND
    jf: tuple[Float[Array, " _"], ...]

    def explicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        w = self.scheme._pad(s, t, params)  # why: the row's own boundary padding, reused unchanged
        dim = self.scheme.grid.ndim
        out = jnp.zeros_like(s)
        for d in range(dim):
            shape = [1] * (dim + 1)
            shape[d] = self.jf[d].shape[0]
            g = self.scheme.sweep_fluxes(w, d) / self.jf[d].reshape(shape)
            out = out - jnp.diff(g, axis=d) * float(self.scheme.grid.shape[d])
        return out

    def implicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Any) -> Any:
        return 1.0 / self.scheme.rate(s)

    def conserved_totals(self, s: Any) -> Any:
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        return self.scheme.ops_per_step()


def _inconsistent_metric_case(stretched: bool) -> tuple[SolverEntry, Case]:
    """Return the 2D P04-C03 grid case (or the uniform grid of that shape), ``FarField(w_inf)`` sides, 20 steps."""
    row = registry.get(EULER_2D_KEY)
    geometry = {**GRIDS[2]} if stretched else {k: v for k, v in GRIDS[2].items() if k not in ("maps", "betas")}
    base = row.factory(
        **geometry,
        rules=tuple((FarField(W_INF[2]), FarField(W_INF[2])) for _ in range(2)),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
        mu=0.0,
    )
    assert isinstance(base, AbstractCompressibleModel)
    grid = base.scheme.grid
    nodes = np.asarray(grid.coordinates("node"))
    jf = []
    for d, n in enumerate(grid.shape):
        x_nodes = nodes[:, 0, 0] if d == 0 else nodes[0, :, 1]
        jf.append(jnp.asarray(np.gradient(x_nodes, np.linspace(0.0, 1.0, n + 1))))
    model = _LocalInconsistentMetric(scheme=base.scheme, jf=tuple(jf))
    state0 = primitive_to_conserved(
        IdealGas(SMOKE_GAMMA, SMOKE_GAS_CONSTANT),
        jnp.broadcast_to(jnp.asarray(W_INF[2], dtype=jnp.float64), (*GRIDS[2]["shape"], 4)),
    )
    dt0 = SMOKE_CFL * float(model.max_stable_dt(state0, {}))
    t_end = (N_STEPS[2] - 0.5) * dt0
    dt = t_end / N_STEPS[2]
    case = Case(model, SSPRK3(), state0, {}, dt, N_STEPS[2], jnp.sum)
    entry = SolverEntry(metadata=model.metadata, factory=lambda **_: model, smoke_case=lambda: case)
    return entry, case


def _defect_and_tol(case: Case) -> tuple[float, float]:
    s1 = run_case(case)
    defect = float(jnp.max(jnp.abs(s1 - case.state0)))
    scale = float(jnp.max(jnp.abs(case.state0)))
    return defect, roundoff_atol(case.n_steps * case.model.ops_per_step(), scale, case.state0.dtype)


@pytest.mark.slow  # measured 41.2 s (19.1 s with the break plugin), above the 10 s per-case rule
def test_inconsistent_metric_breaks_free_stream_compressible():
    """Negative control of P04-C03: the metric inside the difference (Thomas and Lombard 1979 GCL error).

    It breaks free-stream preservation on the stretched 2D grid by at least NEGATIVE_CONTROL_FACTOR times the round-off
    tolerance (prototype 1.595), and the same model passes on the uniform grid of the same shape (prototype
    7.6e-15), so the stretching is what P04-C03 exercises. No reference key.
    """
    entry, case = _inconsistent_metric_case(stretched=True)
    with pytest.raises(ToleranceError):
        CATALOG["free_stream"](entry, case)
    defect, tol = _defect_and_tol(case)
    assert defect >= NEGATIVE_CONTROL_FACTOR * tol
    entry_u, case_u = _inconsistent_metric_case(stretched=False)
    CATALOG["free_stream"](entry_u, case_u)


# P7F-C06 (docs/design/phase-7F.md revision 2, section 8): the ALE geometric conservation law on moving meshes.
# Append-only file, so the extra imports follow here; every new test name contains "ale" (``-k ale``).
import itertools  # noqa: E402  # why: append-only file (P7F-C06), imports cannot move to the top

import equinox as eqx  # noqa: E402  # why: append-only file (P7F-C06), imports cannot move to the top
import jax  # noqa: E402  # why: append-only file (P7F-C06), imports cannot move to the top

from cfdlab.fem.space import FunctionSpace  # noqa: E402  # why: append-only file (P7F-C06)
from cfdlab.fsi.ale1d import ALEAcoustics1D, linear_nodes  # noqa: E402  # why: append-only file (P7F-C06)
from cfdlab.fsi.ale2d import ALETransport2D, quad_areas  # noqa: E402  # why: append-only file (P7F-C06)
from cfdlab.fsi.mesh_motion import HarmonicExtension  # noqa: E402  # why: append-only file (P7F-C06)
from cfdlab.linalg.dense import DenseLU  # noqa: E402  # why: append-only file (P7F-C06)
from cfdlab.meshes.quad import structured_quad_mesh  # noqa: E402  # why: append-only file (P7F-C06)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff  # noqa: E402  # why: append-only file

ALE_STEPS = 20
ALE_1D_CELLS, ALE_1D_DT, ALE_1D_AMP, ALE_1D_STATE = 32, 0.01, 0.3, (1.3, 0.0)
ALE_2D_CELLS, ALE_2D_DT, ALE_2D_PHI = 16, 0.05, 1.7
ALE_2D_OPS_PER_CELL = 16  # section 8 C06: shoelace areas and four face sweeps per cell


@pytest.mark.slow  # measured 16.50 s loaded (2026-11-30; 2.25 s in an earlier run), idle re-time decides
def test_ale_free_stream_1d():
    """DGCL of the 1D ALE midpoint scheme (Thomas and Lombard 1979, doi:10.2514/3.61273): free stream kept.

    ``ALEAcoustics1D`` with ``n = 32``, uniform ``(p, u) = (1.3, 0)``, both ends fixed (``w_b = 0``), interior
    nodes moved randomly at every time level (amplitude ``0.3 / n``, keys ``fold_in(key(3), k)``), 20 steps of
    ``dt = 0.01``. ``|K|^{n+1} - |K|^n = dt (w_R - w_L)`` makes the mesh-velocity flux cancel the area change, so
    ``assert_roundoff(max |q - q_bar|, scale = 1.3, n_ops = 20 x 40 n)``. No reference key.
    """
    n = ALE_1D_CELLS
    fl = ALEAcoustics1D(n_cells=n, length0=1.0, rho=1.2, c=0.8)
    q_bar = jnp.broadcast_to(jnp.asarray(ALE_1D_STATE, dtype=jnp.float64), (n, 2))
    base = linear_nodes(jnp.asarray(1.0, dtype=jnp.float64), n)
    key = jax.random.key(3)

    def nodes_at(k: int) -> Float[Array, " n1"]:
        shift = ALE_1D_AMP / n * jax.random.uniform(jax.random.fold_in(key, k), (n + 1,), jnp.float64, -1.0, 1.0)
        return base + shift.at[0].set(0.0).at[-1].set(0.0)

    step = eqx.filter_jit(lambda q, a, b, w, h: fl.solve_nodes(q, a, b, w, h, None))
    q, nodes = q_bar, nodes_at(0)
    for k in range(1, ALE_STEPS + 1):
        nodes1 = nodes_at(k)
        q, _ = step(q, nodes, nodes1, jnp.asarray(0.0), jnp.asarray(ALE_1D_DT))
        nodes = nodes1
    assert_roundoff(
        float(jnp.max(jnp.abs(q - q_bar))),
        scale=ALE_1D_STATE[0],
        n_ops=ALE_STEPS * fl.ops_per_solve(),
        dtype="float64",
        label="P7F-C06.ale_free_stream_1d",
    )


def _ale_mesh():
    """Return the unit square with ``16 x 16`` Q1 cells (the reference configuration of section 8 C06)."""
    return structured_quad_mesh((ALE_2D_CELLS, ALE_2D_CELLS), (0.0, 0.0), (1.0, 1.0))


def _ale_harmonic_nodes() -> list[Float[Array, "n_nodes 2"]]:
    """Node sets at ``t_k = k dt``: the Q1 harmonic extension of ``(0.04 sin(pi x) sin(t), 0)`` on ``y = 0``.

    Every boundary node is constrained: zero on ``x = 0, 1`` and ``y = 1``, tangential on ``y = 0`` (corners fixed
    because ``sin(pi x)`` vanishes there). The interior motion is the extension itself.
    """
    mesh = _ale_mesh()
    space = FunctionSpace(mesh, 1)
    bnd = space.dofmap.boundary_dofs
    ext = HarmonicExtension(space, bnd, DenseLU(throw=True))
    xb = mesh.nodes[bnd]
    shape = jnp.where(xb[:, 1] == 0.0, 0.04 * jnp.sin(jnp.pi * xb[:, 0]), 0.0)
    out = []
    for k in range(ALE_STEPS + 1):
        t = k * ALE_2D_DT
        g = jnp.stack([shape * jnp.sin(t), jnp.zeros_like(shape)], axis=1)
        out.append(mesh.nodes + ext(g))
    return out


def _ale_prescribed_nodes() -> list[Float[Array, "n_nodes 2"]]:
    """Node sets of the prototype's analytic field (zero normal motion on the walls of the unit square).

    ``dx = 0.08 sin(pi x) sin(pi y) sin(3 t) + 0.04 sin(pi x) (1 - y)^2 sin(t)``,
    ``dy = 0.06 sin(2 pi x) sin(pi y) cos(2 t)``.
    """
    x = _ale_mesh().nodes
    px, py = jnp.pi * x[:, 0], jnp.pi * x[:, 1]
    out = []
    for k in range(ALE_STEPS + 1):
        t = k * ALE_2D_DT
        dx = 0.08 * jnp.sin(px) * jnp.sin(py) * jnp.sin(3 * t) + 0.04 * jnp.sin(px) * (1 - x[:, 1]) ** 2 * jnp.sin(t)
        dy = 0.06 * jnp.sin(2 * px) * jnp.sin(py) * jnp.cos(2 * t)
        out.append(x + jnp.stack([dx, dy], axis=1))
    return out


def _ale_dgcl_defect(op: ALETransport2D, nodes: list[Float[Array, "n_nodes 2"]]) -> tuple[float, float]:
    """Return ``max_{n, K} |A^{n+1} - A^n - sum_f dV_f|`` and the maximum coordinate magnitude ``max_{n, j} |x_j|``.

    ``dV_f = dt w_f . N_f`` are the operator's swept volumes (midpoint geometry, or old-time geometry for the
    negative control). The shoelace operands are node coordinates, so their size is the round-off scale
    (amendment 8), not the cell area.
    """
    cells = op.mesh.cells
    defect, coord = 0.0, 0.0
    for x0, x1 in itertools.pairwise(nodes):
        a0, a1 = quad_areas(x0, cells), quad_areas(x1, cells)
        d = a1 - a0 - jnp.sum(op.swept_volumes(x0, x1), axis=1)
        defect = max(defect, float(jnp.max(jnp.abs(d))))
        coord = max(coord, float(jnp.max(jnp.abs(x0))), float(jnp.max(jnp.abs(x1))))
    return defect, coord


def _ale_check_dgcl(op: ALETransport2D, nodes: list[Float[Array, "n_nodes 2"]], label: str) -> None:
    defect, coord = _ale_dgcl_defect(op, nodes)
    assert_roundoff(defect, scale=coord, n_ops=ALE_2D_OPS_PER_CELL, dtype="float64", label=label)


def _ale_check_uniform(op: ALETransport2D, nodes: list[Float[Array, "n_nodes 2"]], label: str) -> None:
    """Uniform ``phi = 1.7`` after ``ALE_STEPS`` steps (a consequence of the DGCL with ``a = 0``)."""
    phi0 = jnp.full((op.mesh.cells.shape[0],), ALE_2D_PHI, dtype=jnp.float64)
    phi = phi0
    for x0, x1 in itertools.pairwise(nodes):
        phi = op.step(phi, x0, x1, ALE_2D_DT)
    assert_array_roundoff(phi, phi0, n_ops=ALE_STEPS * ALE_2D_OPS_PER_CELL, dtype="float64", label=label)


@pytest.mark.slow  # measured 51.14 s loaded (2026-11-30; 6.02 s in an earlier run), idle re-time decides
def test_ale_dgcl_2d_harmonic():
    """DGCL in 2D (Farhat, Geuzaine and Grandmont 2001, doi:10.1006/jcph.2001.6932) under harmonic mesh motion.

    ``ALETransport2D`` on the unit square ``16 x 16``, ``a = (0, 0)``, nodes from the Q1 harmonic extension of
    ``(0.04 sin(pi x) sin(t), 0)`` on ``y = 0``, 20 steps of ``dt = 0.05``. Per cell ``|A^{n+1} - A^n - dt sum_f
    (w_f . n_f) |f||`` by ``assert_roundoff`` (scale the maximum coordinate magnitude, ``n_ops = 16``, amendment 8):
    the bilinear-in-time area has a linear rate that the midpoint geometry integrates exactly. Uniform ``phi = 1.7``
    is preserved (``assert_array_roundoff``, ``n_ops = 20 x 16``). No reference key.

    This case cannot detect the old-time-geometry bug: the boundary motion is in x only, so every cell area changes
    linearly in time and old-time geometry is exact here too. It is a consistency check of harmonic mesh motion; the
    prescribed case is the one that discriminates.
    """
    nodes = _ale_harmonic_nodes()
    op = ALETransport2D(_ale_mesh(), (0.0, 0.0))
    _ale_check_dgcl(op, nodes, "P7F-C06.ale_dgcl_2d_harmonic")
    _ale_check_uniform(op, nodes, "P7F-C06.ale_uniform_2d_harmonic")


@pytest.mark.slow  # measured 10.78 s loaded (2026-11-30; 1.28 s in an earlier run), idle re-time decides
def test_ale_dgcl_2d_prescribed():
    """DGCL in 2D (Thomas and Lombard 1979, doi:10.2514/3.61273) under the prototype's prescribed mesh motion.

    Same operator, checks and tolerances as the harmonic case; the analytic field includes the tangential wall
    term on ``y = 0`` and a y-motion, so areas change quadratically in time and this case discriminates midpoint
    from old-time geometry. Prototype defect 2.2e-16 (operand scale about 1, amendment 8). No reference key.
    """
    nodes = _ale_prescribed_nodes()
    op = ALETransport2D(_ale_mesh(), (0.0, 0.0))
    _ale_check_dgcl(op, nodes, "P7F-C06.ale_dgcl_2d_prescribed")
    _ale_check_uniform(op, nodes, "P7F-C06.ale_uniform_2d_prescribed")


def test_ale_geometry_at_old_time_breaks_dgcl():
    """Negative control of P7F-C06: geometry at ``nodes^n`` (not the midpoint) violates the DGCL.

    ``ALETransport2D(negative_control=True)`` on the prescribed motion: the swept volumes miss the ``O(dx^2)``
    quadratic part of the area change (Farhat, Geuzaine and Grandmont 2001, doi:10.1006/jcph.2001.6932), so the
    same round-off check raises ``ToleranceError``. Prototype defect 2.55e-6 against round-off about 1e-16.
    """
    nodes = _ale_prescribed_nodes()
    op = ALETransport2D(_ale_mesh(), (0.0, 0.0), negative_control=True)
    with pytest.raises(ToleranceError):
        _ale_check_dgcl(op, nodes, "P7F-C06.ale_old_time_geometry")

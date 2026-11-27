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

"""Discrete conservation of the registered finite-volume rows (criterion P03-C06).

A finite-volume update ``du_i/dt = -(F_{i+1/2} - F_{i-1/2})/h`` with one numerical flux per face telescopes,
so on a periodic grid the totals ``T_c = h sum_i u_{i,c}`` are constant for every SSPRK3 step up to round-off
(LeVeque 2002, section 4.1; the Lax-Wendroff theorem needs exactly this form). Checked for every row that
claims ``conservation``: the CATALOG check on the smoke case, and 200 steps from discontinuous data (shocks,
rarefactions and, for Euler, a periodic double Riemann problem) where the limiters, WENO weights and flux
switches are all active.

The contract is docs/design/phase-03.md, section 10 P03-C06 (gate ``-k fv1d``); amendment 12 sets the
advection smoke data. Parametrized over ``registry.select(family = "fv", invariant = "conservation")``. No
reference-registry key is used.

References
----------
- LeVeque, R. J. (2002), Finite Volume Methods for Hyperbolic Problems, Cambridge University Press.
  doi:10.1017/CBO9780511791253
- Sod, G. A. (1978), A survey of several finite difference methods for systems of nonlinear hyperbolic
  conservation laws, Journal of Computational Physics 27, 1-31. doi:10.1016/0021-9991(78)90023-2
"""

import math
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.bc import SlipWall
from cfdlab.compressible.cases import SMOKE_CFL, SMOKE_GAMMA, SMOKE_GAS_CONSTANT, SMOKE_MU, fixed_dt_case
from cfdlab.compressible.eos import primitive_to_conserved
from cfdlab.compressible.models import AbstractCompressibleModel
from cfdlab.core.interfaces import AbstractObservable, Case, SnapshotRecorder, SolverEntry
from cfdlab.fv.models import AbstractFV1DModel
from cfdlab.lbm.boundaries import HalfwayBounceBack
from cfdlab.lbm.lattices import Lattice, d2q9, d3q19, d3q27, equilibrium
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel
from cfdlab.lbm.streaming import stream, stream_index_map
from cfdlab.particles.cell_list import CellListSpec
from cfdlab.particles.kdk import PredictorKDK
from cfdlab.sph.cases import droplet_state, hydrostatic_tank_state
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.isph import ISPH, ISPHState
from cfdlab.sph.kernels import WendlandC2
from cfdlab.sph.operators import PairGeometry
from cfdlab.sph.walls import AbstractSPHWall, DummyWall, SPHState, WallValues
from cfdlab.sph.wcsph import WCSPH, AbstractSPHModel
from cfdlab.testing.invariants import CATALOG
from cfdlab.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.invariants

ENTRIES = tuple(e for e in registry.select(family="fv", invariant="conservation") if e.metadata.key.startswith("fv1d."))
IDS = [e.metadata.key for e in ENTRIES]
N_CELLS = 100
CFL = 0.5
N_STEPS = 200
LAW_PARAMS: dict[str, dict[str, float]] = {"advection1d": {"a": 1.0}, "burgers1d": {}, "euler1d": {"gamma": 1.4}}
SOD_LEFT = (1.0, 0.0, 1.0)
SOD_RIGHT = (0.125, 0.0, 0.1)


class _StateObservable(AbstractObservable):
    """Test-local observable returning the state itself, so ``integrate`` stacks every step."""

    name: ClassVar[str] = "state"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return s


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_conservation_fv1d_smoke(entry: SolverEntry) -> None:
    """Conservation (LeVeque 2002, section 4.1): ``CATALOG["conservation"]`` on the row's smoke case.

    Law: the telescoping face sum keeps ``h sum_i u_i`` constant; the check asserts ``max |T(t) - T(0)|`` at
    round-off with ``scale = max |T(0)|``, ``n_ops = 16 x ops_per_step``. No reference key.
    """
    CATALOG["conservation"](entry, entry.smoke_case())


def _discontinuous_state(model: Any, equations: str) -> Any:
    """Return the P03-C06 discontinuous data at the cell centers (conservative variables, ``(n, ncomp)``)."""
    x = model.scheme.grid.coordinates("cell")[:, 0]
    if equations == "advection1d":
        u = jnp.where((x > 0.25) & (x < 0.5), 1.0, jnp.where((x > 0.6) & (x < 0.8), 0.5, 0.0))
        return u[:, None]
    inside = (x > 0.25) & (x < 0.75)
    if equations == "burgers1d":
        return jnp.where(inside, 1.0, 0.0)[:, None]
    w = jnp.where(inside[:, None], jnp.asarray(SOD_LEFT), jnp.asarray(SOD_RIGHT))
    return model.scheme.law.from_primitive(w)


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_conservation_fv1d_discontinuous(entry: SolverEntry) -> None:
    """Conservation (LeVeque 2002, section 4.1) from discontinuous periodic data over 200 SSPRK3 steps.

    Law: as above, with active limiters and flux switches. ``make_model(n = 100, periodic)``; data: advection
    the P02-C03 two pulses, Burgers ``1`` on ``(0.25, 0.75)`` else 0 (a shock and a rarefaction), Euler the Sod
    states (Sod 1978) inside ``(0.25, 0.75)`` and the right Sod state outside; ``dt = 0.5 h / max |lambda(u0)|``.
    Per component ``assert_roundoff(|T_c(final) - T_c(0)|, scale = max over steps of h sum_i |u_{i,c}|,
    n_ops = 200 x ops_per_step)``. No reference key.
    """
    m = entry.metadata
    model = entry.factory(n=N_CELLS, boundary="periodic", **LAW_PARAMS[m.equations])
    assert isinstance(model, AbstractFV1DModel)
    u0 = _discontinuous_state(model, m.equations)
    dt = float(CFL * model.max_stable_dt(u0, {}))
    final, (states,) = integrate(
        model,
        SSPRK3(),
        u0,
        t0=0.0,
        dt=dt,
        n_snapshots=N_STEPS,
        recorder=SnapshotRecorder((_StateObservable(),), every=1),
        params={},
        checkpoint_inner=False,
    )
    history = np.concatenate([np.asarray(u0)[None], np.asarray(states)], axis=0)
    assert history.shape == (N_STEPS + 1, N_CELLS, u0.shape[1])
    assert np.all(np.isfinite(history)), f"{m.key}: non-finite state"
    h = model.scheme.h
    t0, t1 = np.asarray(model.conserved_totals(u0)), np.asarray(model.conserved_totals(final))
    scale = h * np.max(np.sum(np.abs(history), axis=1), axis=0)
    for c in range(u0.shape[1]):
        assert_roundoff(
            float(abs(t1[c] - t0[c])),
            scale=float(scale[c]),
            n_ops=N_STEPS * model.ops_per_step(),
            dtype="float64",
            label=f"{m.key}:discontinuous conservation component {c}",
        )


# ---------------------------------------------------------------------------------------------------------------
# Phase 04, criterion P04-C05 (docs/design/phase-04.md section 12, gate ``-k compressible``). Rows are the five
# ``.compressible.`` keys selected by key, not by claimed invariant (section 14.4). ``riemann_data`` repeats the
# P04-C04 helper of tests/invariants/test_symmetry.py with its draw order (amendment 15: rho, then v, then p).
# References: Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer,
# doi:10.1007/b79761; LeVeque (2002) as in the module docstring.
# ---------------------------------------------------------------------------------------------------------------

N_COMPRESSIBLE_ROWS = 5
RIEMANN_TABLE = 8
DISC_SHAPE = {2: (32, 32), 3: (16, 16, 16)}
DISC_STEPS = {2: 40, 3: 20}


def compressible_rows(**filters: Any) -> tuple[SolverEntry, ...]:
    """Return the ``fv`` registry rows whose key contains ``.compressible.`` (section 12 selection helper)."""
    return tuple(e for e in registry.select(family="fv", **filters) if ".compressible." in e.metadata.key)


COMPRESSIBLE = compressible_rows()
COMPRESSIBLE_IDS = [e.metadata.key for e in COMPRESSIBLE]
EULER2D = tuple(e for e in COMPRESSIBLE if e.metadata.equations == "euler2d")
ZS_KEY = "fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3"


def _zs_slow(entries: tuple[SolverEntry, ...]) -> list[Any]:
    """Mark only the Zhang-Shu row slow: idle re-time keeps it out of the fast tier's 60 s file budget."""
    return [pytest.param(e, marks=pytest.mark.slow) if e.metadata.key == ZS_KEY else e for e in entries]


def _cndim(entry: SolverEntry) -> int:
    return 3 if entry.metadata.key.startswith("fv3d.") else 2


def riemann_data(model: AbstractCompressibleModel, seed: int = 0) -> Any:
    """Return piecewise-constant conserved data with planar jumps at different positions per axis.

    A table of 8 admissible primitive states from ``numpy.random.default_rng(seed)`` (``rho`` in ``[0.5, 2]``,
    ``v_d`` in ``[-0.5, 0.5]``, ``p`` in ``[0.3, 2]``, drawn in that order); cell ``i`` takes row ``(sum_d (d + 1)
    [x_d > 0.3 + 0.1 d]) mod 8`` at its centre.
    """
    grid = model.scheme.grid
    dim = grid.ndim
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.5, 2.0, RIEMANN_TABLE)
    vel = rng.uniform(-0.5, 0.5, (RIEMANN_TABLE, dim))
    p = rng.uniform(0.3, 2.0, RIEMANN_TABLE)
    table = np.concatenate([rho[:, None], vel, p[:, None]], axis=1)
    x = np.asarray(grid.coordinates("cell"))
    index = sum((d + 1) * (x[..., d] > 0.3 + 0.1 * d).astype(int) for d in range(dim)) % RIEMANN_TABLE
    return primitive_to_conserved(model.scheme.law.eos, jnp.asarray(table[index]))


def _riemann_case(entry: SolverEntry, rule: Any) -> Any:
    """Build the unit square/cube with ``rule`` on every side, ``riemann_data`` and exactly ``DISC_STEPS[D]`` steps."""
    dim = _cndim(entry)
    model = entry.factory(
        shape=DISC_SHAPE[dim],
        lower=(0.0,) * dim,
        upper=(1.0,) * dim,
        rules=tuple((rule, rule) for _ in range(dim)),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
        mu=SMOKE_MU if ".compressible.ns." in entry.metadata.key else 0.0,
    )
    assert isinstance(model, AbstractCompressibleModel)
    state0 = riemann_data(model)
    dt0 = SMOKE_CFL * float(model.max_stable_dt(state0, {}))
    case = fixed_dt_case(model, state0, t_end=DISC_STEPS[dim] * dt0, cfl=SMOKE_CFL)
    assert case.n_steps == DISC_STEPS[dim], f"step rule gave {case.n_steps} steps, expected {DISC_STEPS[dim]}"
    return case


def _assert_component_conservation(entry: SolverEntry, case: Any, components: tuple[int, ...], tag: str) -> None:
    """Run ``case`` recording every step; per component assert ``|T_c(final) - T_c(0)|`` at round-off.

    ``scale = max over steps of sum_cells vol |u_c|`` (summed magnitudes, because the mean momenta are small),
    ``n_ops = n_steps x ops_per_step``.
    """
    model = case.model
    final, (states,) = integrate(
        model,
        case.stepper,
        case.state0,
        t0=0.0,
        dt=case.dt,
        n_snapshots=case.n_steps,
        recorder=SnapshotRecorder((_StateObservable(),), every=1),
        params=case.params,
        checkpoint_inner=False,
    )
    u0 = np.asarray(case.state0)
    history = np.concatenate([u0[None], np.asarray(states)], axis=0)
    assert history.shape == (case.n_steps + 1, *u0.shape)
    assert np.all(np.isfinite(history)), f"{entry.metadata.key}: non-finite state"
    vol = np.asarray(model.scheme.volumes())
    dim = vol.ndim
    scale = np.max(np.sum(vol[None, ..., None] * np.abs(history), axis=tuple(range(1, dim + 1))), axis=0)
    t0, t1 = np.asarray(model.conserved_totals(case.state0)), np.asarray(model.conserved_totals(final))
    for c in components:
        assert_roundoff(
            float(abs(t1[c] - t0[c])),
            scale=float(scale[c]),
            n_ops=case.n_steps * model.ops_per_step(),
            dtype="float64",
            label=f"{entry.metadata.key}:{tag} conservation component {c}",
        )


def test_conservation_compressible_rows_are_the_five_keys() -> None:
    """Selection sanity for P04-C05: five ``.compressible.`` rows (two 3D, two ``euler2d``), by key."""
    assert len(COMPRESSIBLE) == N_COMPRESSIBLE_ROWS
    assert sum(_cndim(e) == 3 for e in COMPRESSIBLE) == 2
    assert len(EULER2D) == 2


@pytest.mark.parametrize("entry", COMPRESSIBLE, ids=COMPRESSIBLE_IDS)
def test_conservation_compressible_smoke(entry: SolverEntry) -> None:
    """Discrete conservation (LeVeque 2002, section 4.1; telescoping face fluxes) on the row's smoke case.

    ``CATALOG["conservation"](entry, entry.smoke_case())``: one SSPRK3 step on the periodic ``(16, 16)`` square or
    ``(4, 4, 4)`` cube; ``scale = max |totals|``, tolerance ``7.25e-10 x scale`` (2D Euler) and ``4.0e-10 x
    scale`` (3D Euler), NS rows twice the operation count. No reference key.
    """
    CATALOG["conservation"](entry, entry.smoke_case())


@pytest.mark.parametrize("entry", _zs_slow(COMPRESSIBLE), ids=COMPRESSIBLE_IDS)
def test_conservation_compressible_discontinuous(entry: SolverEntry) -> None:
    """Discrete conservation (LeVeque 2002, section 4.1) from periodic multi-state Riemann data (Toro 2009).

    ``riemann_data`` on the periodic ``(32, 32)`` square, 40 steps (2D rows), and ``(16, 16, 16)`` cube, 20 steps
    (3D rows), ``cfl = 0.4`` through ``fixed_dt_case`` (NS rows ``mu = 0.01``). Per component ``assert_roundoff(
    |T_c(final) - T_c(0)|, scale = max over steps of sum_cells vol |u_c|, n_ops = n_steps x ops_per_step)``;
    tolerances 2D ``1.1e-7 x scale``, 3D ``4.3e-7 x scale`` (Euler). No reference key.
    """
    case = _riemann_case(entry, Periodic())
    n_comp = _cndim(entry) + 2
    _assert_component_conservation(entry, case, tuple(range(n_comp)), "discontinuous")


@pytest.mark.parametrize("entry", _zs_slow(EULER2D), ids=[e.metadata.key for e in EULER2D])
def test_conservation_compressible_slip_walls(entry: SolverEntry) -> None:
    """Conservation of mass and energy in a closed ``SlipWall`` box (zero wall mass and energy flux; Toro 2009).

    ``riemann_data`` in the ``(32, 32)`` slip-wall unit square, 40 steps: mass (component 0) and energy (component
    3) with the assertion of the discontinuous test. Momentum is not conserved (the walls exert pressure) and is
    not asserted. No reference key.
    """
    case = _riemann_case(entry, SlipWall())
    _assert_component_conservation(entry, case, (0, 3), "slip-wall")


# Phase 08, criterion P08-C02 (docs/design/phase-08.md section 8; gate ``-k lbm``). Node-wise conservation of the
# lattice Boltzmann collisions (Qian, d'Humieres and Lallemand 1992; Guo, Zheng and Shi 2002 for the forcing), the
# permutation property of streaming and of streaming with halfway bounce-back (Ladd 1994), the CATALOG check on the
# nine LBM rows and the moving-lid mass budget. Scoped exception of section 7: parametrized over
# ``registry.select(family="lbm")`` by key, over lattice names and over boundary configurations.
# References: Qian, d'Humieres and Lallemand (1992) doi:10.1209/0295-5075/17/6/001; Guo, Zheng and Shi (2002)
# doi:10.1103/PhysRevE.65.046308; Ladd (1994) doi:10.1017/S0022112094001771.

LBM = tuple(registry.select(family="lbm"))
LBM_IDS = [e.metadata.key for e in LBM]
LBM_FORCED = tuple(e for e in LBM if e.metadata.key.rsplit(".", 1)[-1] in ("bgk", "trt", "mrt"))
LBM_N_ROWS = 9
LBM_TAU = 0.8
LBM_AMP = 0.05
LBM_FORCE_AMP = 1e-3
LBM_GRID = {2: (6, 5), 3: (4, 3, 5)}
LBM_LATTICE = {lat.name: lat for lat in (d2q9(), d3q19(), d3q27())}
LBM_LATTICES = tuple(LBM_LATTICE)
LBM_BOUNCE_BACK = {
    "d2q9-axis1": ("d2q9", (1,)),
    "d2q9-both": ("d2q9", (0, 1)),
    "d3q19-axis2": ("d3q19", (2,)),
    "d3q27-all": ("d3q27", (0, 1, 2)),
}
LBM_LID_KEY = "lbm.d2q9.bgk"
LBM_LID_N = 16
LBM_LID_U = 0.1
LBM_LID_STEPS = 2000
LBM_LID_MIN_SPEED = 1e-3  # the lid must have set the cavity in motion (measured max |u| about 0.07)


def _lbm_lattice(entry: SolverEntry) -> Lattice:
    """Return the row's lattice from its key ``lbm.<lattice>.<collision>``."""
    return LBM_LATTICE[entry.metadata.key.split(".")[1]]


def _lbm_model(entry: SolverEntry, **kwargs: Any) -> AbstractLatticeBoltzmannModel:
    """Build the row model from ``entry.factory`` (section 8 rule) and narrow its type."""
    model = entry.factory(**kwargs)
    assert isinstance(model, AbstractLatticeBoltzmannModel)
    return model


def _lbm_random_state(lat: Lattice, shape: tuple[int, ...], seed: int) -> Any:
    """Equilibrium of ``rho = 1 + 0.05 N``, ``u = 0.05 N`` times ``1 + 0.05 N`` per population (float64)."""
    rng = np.random.default_rng(seed)
    rho = 1.0 + LBM_AMP * rng.standard_normal(shape)
    u = LBM_AMP * rng.standard_normal((*shape, lat.d))
    feq = np.asarray(equilibrium(lat, jnp.asarray(rho), jnp.asarray(u)))
    return jnp.asarray(feq * (1.0 + LBM_AMP * rng.standard_normal((*shape, lat.q))))


def _lbm_moments(lat: Lattice, f: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the node mass ``sum_i f_i`` and momentum ``sum_i f_i c_i`` (NumPy float64)."""
    fn = np.asarray(f, dtype=np.float64)
    return fn.sum(axis=-1), fn @ np.asarray(lat.velocities, dtype=np.float64)


def _lbm_scales(lat: Lattice, f: Any) -> tuple[float, np.ndarray]:
    """Round-off scales ``max_node sum_i |f_i|`` and, per component, ``max_node sum_i |f_i| |c_ia|``."""
    af = np.abs(np.asarray(f, dtype=np.float64))
    mass = float(af.sum(axis=-1).max())
    mom = (af @ np.abs(np.asarray(lat.velocities, dtype=np.float64))).reshape(-1, lat.d).max(axis=0)
    return mass, mom


def test_conservation_lbm_rows_are_the_nine_keys() -> None:
    """Coverage guard of P08-C02 (no law): ``registry.select(family="lbm")`` yields the nine section 4 rows."""
    assert len(LBM) == LBM_N_ROWS, LBM_IDS
    assert {e.metadata.key.rsplit(".", 1)[-1] for e in LBM_FORCED} == {"bgk", "trt", "mrt"}


@pytest.mark.parametrize("entry", LBM, ids=LBM_IDS)
def test_collision_conserves_lbm(entry: SolverEntry) -> None:
    """Node-wise mass and momentum conservation of the collision (Qian, d'Humieres and Lallemand 1992).

    Law: the non-equilibrium part relaxed by BGK, TRT, MRT or KBC has zero zeroth and first moments, so
    ``sum_i f*_i = sum_i f_i`` and ``sum_i f*_i c_i = sum_i f_i c_i`` at every node. ``tau = 0.8``, random state
    ``rng(1)`` on ``(6, 5)`` or ``(4, 3, 5)``; ``assert_roundoff(max_node |defect|, scale = max_node sum_i |f_i|
    (|c_ia|), n_ops = ops_per_node)``. No reference key.
    """
    lat = _lbm_lattice(entry)
    model = _lbm_model(entry, shape=LBM_GRID[lat.d], tau=LBM_TAU)
    f = _lbm_random_state(lat, LBM_GRID[lat.d], 1)
    fs = model.collision(f)
    (m0, p0), (m1, p1) = _lbm_moments(lat, f), _lbm_moments(lat, fs)
    s_mass, s_mom = _lbm_scales(lat, f)
    n_ops = model.collision.ops_per_node()
    key = entry.metadata.key
    assert_roundoff(np.max(np.abs(m1 - m0)), scale=s_mass, n_ops=n_ops, dtype=f.dtype, label=f"{key} mass")
    for a in range(lat.d):
        d_a = np.max(np.abs(p1[..., a] - p0[..., a]))
        assert_roundoff(d_a, scale=float(s_mom[a]), n_ops=n_ops, dtype=f.dtype, label=f"{key} momentum {a}")


@pytest.mark.parametrize("entry", LBM_FORCED, ids=[e.metadata.key for e in LBM_FORCED])
def test_forced_collision_momentum_lbm(entry: SolverEntry) -> None:
    """Guo forcing changes the node momentum by exactly ``F`` and keeps the mass (Guo, Zheng and Shi 2002).

    Law: with ``rho u = sum f c + F/2`` and the source ``(1 - 1/(2 tau)) S``, ``sum f* c - sum f c = F/(2 tau) + (1 -
    1/(2 tau)) F = F`` and ``sum f* = sum f``. ``F = 1e-3 N(0, 1)``; round-off with the collision scales plus
    ``max |F_a|`` and ``n_ops = ops_per_node + 8 q``. No reference key.
    """
    lat = _lbm_lattice(entry)
    shape = LBM_GRID[lat.d]
    model = _lbm_model(entry, shape=shape, tau=LBM_TAU)
    f = _lbm_random_state(lat, shape, 1)
    force = LBM_FORCE_AMP * np.random.default_rng(2).standard_normal((*shape, lat.d))
    fs = model.collision(f, jnp.asarray(force))
    (m0, p0), (m1, p1) = _lbm_moments(lat, f), _lbm_moments(lat, fs)
    s_mass, s_mom = _lbm_scales(lat, f)
    n_ops = model.collision.ops_per_node() + 8 * lat.q
    key = entry.metadata.key
    assert_roundoff(np.max(np.abs(m1 - m0)), scale=s_mass, n_ops=n_ops, dtype=f.dtype, label=f"{key} forced mass")
    for a in range(lat.d):
        d_a = np.max(np.abs(p1[..., a] - p0[..., a] - force[..., a]))
        s_a = float(s_mom[a]) + float(np.max(np.abs(force[..., a])))
        assert_roundoff(d_a, scale=s_a, n_ops=n_ops, dtype=f.dtype, label=f"{key} forced momentum {a}")


@pytest.mark.parametrize("name", LBM_LATTICES)
def test_streaming_is_permutation_lbm(name: str) -> None:
    """Streaming ``f_i(x + c_i) = f*_i(x)`` on a periodic grid is a permutation of the populations (section 2.2).

    Law: a permutation moves every population and creates none, so mass and momentum are conserved exactly.
    ``stream`` of the label array ``arange(prod(shape) q)`` equals ``stream_index_map`` and sorts back to
    ``arange``, bitwise. No reference key.
    """
    lat = LBM_LATTICE[name]
    shape = LBM_GRID[lat.d]
    size = math.prod(shape) * lat.q
    labels = jnp.arange(size, dtype=jnp.int64).reshape(*shape, lat.q)
    streamed = np.asarray(stream(lat, labels))
    assert np.array_equal(streamed, stream_index_map(lat, shape))
    assert np.array_equal(np.sort(streamed.ravel()), np.arange(size))


@pytest.mark.parametrize("config", list(LBM_BOUNCE_BACK), ids=list(LBM_BOUNCE_BACK))
def test_bounce_back_streaming_is_permutation_lbm(config: str) -> None:
    """Streaming followed by halfway bounce-back at rest is a permutation of the populations (Ladd 1994).

    Law: each population that would leave through a wall returns to its node with the opposite velocity and
    replaces exactly the wrapped population, so labels are moved, never duplicated or lost (exact mass
    conservation of resting walls). Walls on both sides of the listed axes, applied to a float64 label array
    (integers below 2^53, exact); ``np.sort`` of the result equals ``arange``, bitwise. No reference key.
    """
    name, axes = LBM_BOUNCE_BACK[config]
    lat = LBM_LATTICE[name]
    shape = LBM_GRID[lat.d]
    size = math.prod(shape) * lat.q
    labels = jnp.arange(size, dtype=jnp.float64).reshape(*shape, lat.q)
    g = stream(lat, labels)
    for axis in axes:
        for side in (0, 1):
            g = HalfwayBounceBack(axis, side).apply(lat, labels, g, 0.0, None)
    out = np.asarray(g).ravel()
    assert not np.array_equal(out, np.asarray(stream(lat, labels)).ravel())
    assert np.array_equal(np.sort(out), np.arange(size, dtype=np.float64))


@pytest.mark.parametrize("entry", LBM, ids=LBM_IDS)
def test_conservation_lbm(entry: SolverEntry) -> None:
    """Conservation (``CATALOG["conservation"]``) of the row's smoke case: mass and momentum of the periodic box.

    Law: collision conserves node mass and momentum and streaming permutes populations, so the totals of
    ``conserved_totals`` are constant over the smoke steps at round-off (section 4.1 drift table). No reference key.
    """
    CATALOG["conservation"](entry, entry.smoke_case())


def test_moving_lid_mass_lbm() -> None:
    """Exact mass conservation of halfway bounce-back with a tangential wall velocity (Ladd 1994).

    Law: the moving-wall term ``2 w_i rho_w c_i.u_w / c_s^2`` sums to zero over the incoming set of a node when
    ``u_w`` is tangential, so the cavity mass is constant. D2Q9 BGK, ``16 x 16``, four walls, lid ``(0.1, 0)`` on
    (axis 1, side 1), ``tau = 0.8``, 2000 steps from rest; ``assert_roundoff(|M(T) - M(0)|, scale = M(0) = 256,
    n_ops = 2000 ops_per_step)``. A sign or index error leaks about 1e-2 per step. No reference key.
    """
    (entry,) = (e for e in LBM if e.metadata.key == LBM_LID_KEY)
    walls = (
        HalfwayBounceBack(0, 0),
        HalfwayBounceBack(0, 1),
        HalfwayBounceBack(1, 0),
        HalfwayBounceBack(1, 1, wall_velocity=(LBM_LID_U, 0.0)),
    )
    shape = (LBM_LID_N, LBM_LID_N)
    model = _lbm_model(entry, shape=shape, tau=LBM_TAU, boundaries=walls)
    lat = model.lattice
    f0 = equilibrium(lat, jnp.ones(shape), jnp.zeros((*shape, lat.d)))

    @jax.jit
    def run(f: Any) -> Any:
        return jax.lax.fori_loop(0, LBM_LID_STEPS, lambda k, g: model.lattice_step(g, 0.0, None), f)

    f_final = run(f0)
    mass0 = float(np.sum(np.asarray(f0)))
    drift = abs(float(np.sum(np.asarray(f_final))) - mass0)
    u_final = np.abs(np.asarray(model.velocity(f_final, None)))
    assert float(u_final.max()) > LBM_LID_MIN_SPEED
    n_ops = LBM_LID_STEPS * model.ops_per_step()
    assert_roundoff(drift, scale=mass0, n_ops=n_ops, dtype=f0.dtype, label=f"{LBM_LID_KEY} moving-lid mass")


# P09-C03 (docs/design/phase-09.md section 8; amendment 14): SPH momentum, angular momentum and the hydrostatic tank.

SPH = tuple(e for e in registry.select(family="sph") if e.metadata.key.startswith("sph."))
SPH_IDS = [e.metadata.key for e in SPH]
SPH_N_ROWS = 4
SPH_LONG_STEPS = 500  # 5 times the smoke length (section 8 P09-C03)
SPH_DROPLET_N = 16
SPH_DROPLET_OMEGA = 2.0
SPH_DROPLET_H = 1.3 / SPH_DROPLET_N
SPH_DROPLET_EOS = TaitEOS(rho0=1.0, c0=10.0)
SPH_DROPLET_DT = 0.25 * SPH_DROPLET_H / 13.0  # the smoke time step
SPH_DROPLET_SPEC = CellListSpec(
    lower=(-1.0, -1.0),
    upper=(2.0, 2.0),
    periodic=(False, False),
    cutoff=2.0 * SPH_DROPLET_H,
    max_per_cell=16,
    max_neighbours=48,
    ndim=2,
)  # the free drop reaches [-0.22, 1.68] x [-0.55, 1.61] (measured), inside the box
SPH_MORRIS_NU = 0.01
SPH_TANK_LEVELS = (10, 20, 40)
SPH_TANK_T_END = 20.0  # in units of sqrt(H / g)
SPH_TANK_T_AVG = 18.0  # every step of t in [18, 20] sqrt(H / g) is averaged


def _sph_run(model: AbstractSPHModel, s0: SPHState, dt: float, n_steps: int, params: Any) -> SPHState:
    """``n_steps`` PredictorKDK steps of ``model`` from ``s0`` (jitted scan)."""
    stepper = PredictorKDK()

    @jax.jit
    def run(s: SPHState) -> SPHState:
        ss = stepper.init(model, s, 0.0, dt, params)

        def body(c: Any, k: Any) -> tuple[Any, None]:
            s, ss = c
            return stepper.step(model, s, ss, k * dt, dt, params), None

        (s, _), _ = jax.lax.scan(body, (s, ss), jnp.arange(n_steps))
        return s

    s = run(s0)
    assert not bool(s.nl_overflow)
    return s


def _sph_momentum_scale(model: AbstractSPHModel, states: tuple[SPHState, ...]) -> float:
    """``max_d max over states of sum_i m_i |v_i,d|``."""
    return max(
        float(np.max(np.sum(np.asarray(model.masses(s))[:, None] * np.abs(np.asarray(s.particles.velocities)), 0)))
        for s in states
    )


def _sph_assert_momentum(model: AbstractSPHModel, s0: SPHState, s1: SPHState, n_steps: int, label: str) -> None:
    """``assert_roundoff(max_d |P_d(T) - P_d(0)|, scale = max_d sum m |v_d|, n_ops = n_steps ops_per_step)``."""
    drift = float(np.max(np.abs(np.asarray(model.total_momentum(s1)) - np.asarray(model.total_momentum(s0)))))
    scale = _sph_momentum_scale(model, (s0, s1))
    n_ops = n_steps * model.ops_per_step()
    assert_roundoff(drift, scale=scale, n_ops=n_ops, dtype=s0.rho.dtype, label=label)


def _sph_assert_angular(model: AbstractSPHModel, s0: SPHState, s1: SPHState, n_steps: int, label: str) -> None:
    """``assert_roundoff(|L(T) - L(0)|, scale = max over states of sum m |x x v|, n_ops = n_steps ops_per_step)``."""

    def lever(s: SPHState) -> float:
        x, v = np.asarray(s.particles.positions), np.asarray(s.particles.velocities)
        return float(np.sum(np.asarray(model.masses(s)) * np.abs(x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0])))

    drift = abs(float(model.angular_momentum(s1)) - float(model.angular_momentum(s0)))
    scale = max(lever(s0), lever(s1))
    n_ops = n_steps * model.ops_per_step()
    assert_roundoff(drift, scale=scale, n_ops=n_ops, dtype=s0.rho.dtype, label=label)


SPHRowState = SPHState | ISPHState


def _sph_row_run(case: Case, n_steps: int) -> SPHRowState:
    """``n_steps`` steps of the row's own ``case.stepper`` from ``case.state0`` (jitted scan, same ``dt``)."""
    model, stepper, dt, params = case.model, case.stepper, case.dt, case.params

    @jax.jit
    def run(s: Any) -> Any:
        ss = stepper.init(model, s, 0.0, dt, params)

        def body(c: Any, k: Any) -> tuple[Any, None]:
            s, ss = c
            return stepper.step(model, s, ss, k * dt, dt, params), None

        (s, _), _ = jax.lax.scan(body, (s, ss), jnp.arange(n_steps))
        return s

    s = run(case.state0)
    assert isinstance(s, SPHState | ISPHState)
    assert not bool(s.nl_overflow)
    return s


def _sph_row_masses(model: Any, s: SPHRowState) -> np.ndarray:
    """Particle masses of an SPH row: ``model.masses`` (WCSPH family) or ``rho0 V_i`` on active slots (ISPH)."""
    if isinstance(model, AbstractSPHModel) and isinstance(s, SPHState):
        return np.asarray(model.masses(s))
    assert isinstance(model, ISPH)
    return model.rho0 * np.where(np.asarray(s.particles.active), np.asarray(s.particles.volumes), 0.0)


def _sph_row_momentum(model: Any, s: SPHRowState) -> Any:
    """``sum_i m_i v_i`` of an SPH row: ``total_momentum`` (WCSPH family) or ``conserved_totals`` (ISPH)."""
    if isinstance(model, AbstractSPHModel) and isinstance(s, SPHState):
        return model.total_momentum(s)
    assert isinstance(model, ISPH)
    assert isinstance(s, ISPHState)
    return model.conserved_totals(s)


def _sph_row_assert_momentum(case: Case, s1: SPHRowState, n_steps: int, label: str) -> None:
    """``assert_roundoff(max_d |P_d(T) - P_d(0)|, scale = max_d sum m |v_d|, n_ops = n_steps ops_per_step)``."""
    model, s0 = case.model, case.state0
    drift = float(np.max(np.abs(np.asarray(_sph_row_momentum(model, s1)) - np.asarray(_sph_row_momentum(model, s0)))))
    scale = max(
        float(np.max(np.sum(_sph_row_masses(model, s)[:, None] * np.abs(np.asarray(s.particles.velocities)), 0)))
        for s in (s0, s1)
    )
    n_ops = n_steps * model.ops_per_step()
    assert_roundoff(drift, scale=scale, n_ops=n_ops, dtype=s0.particles.velocities.dtype, label=label)


def _sph_droplet_model(name: str, nu: float = 0.0) -> AbstractSPHModel:
    """Build a droplet model of section 8 P09-C03 (no wall, open bounded cell list)."""
    common: dict[str, Any] = {
        "kernel": WendlandC2(ndim=2),
        "eos": SPH_DROPLET_EOS,
        "spec": SPH_DROPLET_SPEC,
        "h": SPH_DROPLET_H,
        "cap": SPH_DROPLET_N * SPH_DROPLET_N,
        "alpha": 0.1,
        "nu": nu,
    }
    if name == "wcsph":
        return WCSPH(**common)
    return DeltaWCSPH(delta=0.1, **common)


def _sph_droplet() -> SPHState:
    return droplet_state(SPH_DROPLET_N, omega=SPH_DROPLET_OMEGA, key=jax.random.key(0))


def test_sph_rows_are_the_two_keys() -> None:
    """Selection sanity for P09-C03: the ``sph.`` rows of the key-scoped selection of section 8.

    The two WCSPH rows of the contract, extended by the TVF (step 948d702) and ISPH (step b992ef7) rows.
    """
    assert len(SPH) == SPH_N_ROWS
    assert sorted(SPH_IDS) == [
        "sph.deltawcsph.wendland2.kdk",
        "sph.isph.wendland2.projection",
        "sph.tvf.wendland2.kdk",
        "sph.wcsph.av.wendland2.kdk",
    ]


@pytest.mark.parametrize("entry", SPH, ids=SPH_IDS)
def test_sph_linear_momentum_periodic(entry: SolverEntry) -> None:
    """Linear momentum conservation of SPH (Monaghan 1992): antisymmetric pair forces on the periodic box.

    The pressure, artificial-viscosity and Morris pair terms are antisymmetric in ``i, j`` (``grad_i W_ij =
    -grad_j W_ij``), so ``sum m v`` is constant. The smoke state run 500 steps (5 times the smoke length, same
    ``dt``): ``assert_roundoff(max_d |P_d(T) - P_d(0)|, scale = max_d sum m |v_d| over both states, n_ops = 500
    ops_per_step)``. ``P(0) = (0.5, 0.2)``, so the totals are not vacuous. No reference key.

    Each row runs with its own smoke-case stepper and state type (``PredictorKDK`` and ``SPHState`` for the WCSPH
    rows, ``TVFKDK`` for TVF, ``ISPHStepper`` and ``ISPHState`` for ISPH; Phase 09 amendment 24).
    """
    case = entry.smoke_case()
    s1 = _sph_row_run(case, SPH_LONG_STEPS)
    assert float(np.max(np.abs(np.asarray(_sph_row_momentum(case.model, case.state0))))) > 0.1
    _sph_row_assert_momentum(case, s1, SPH_LONG_STEPS, f"{entry.metadata.key} periodic momentum")


@pytest.mark.parametrize("name", ["wcsph", "deltawcsph"])
def test_sph_angular_momentum_droplet(name: str) -> None:
    """Angular and linear momentum of a free SPH drop (Monaghan 1992; central pair forces along ``x_ij``).

    The pressure and Monaghan viscosity pair forces act along ``x_ij``, so ``sum m x x v`` is conserved exactly
    in exact arithmetic. ``droplet_state(16, omega = 2)`` (rigid rotation plus drift plus noise, ``key(0)``), no
    walls, not periodic, ``alpha = 0.1`` (``DeltaWCSPH``: ``delta = 0.1``), ``PredictorKDK``, 500 steps:
    ``assert_roundoff(|L(T) - L(0)|, scale = max sum m |x x v|, n_ops = 500 ops_per_step)`` and the same for
    both momentum components. ``L(0) = 0.2295``; the drop expands, so neighbour lists change. No reference key.
    """
    model = _sph_droplet_model(name)
    s0 = _sph_droplet()
    s1 = _sph_run(model, s0, SPH_DROPLET_DT, SPH_LONG_STEPS, {})
    assert abs(float(model.angular_momentum(s0))) > 0.1
    _sph_assert_angular(model, s0, s1, SPH_LONG_STEPS, f"sph droplet {name} angular momentum")
    _sph_assert_momentum(model, s0, s1, SPH_LONG_STEPS, f"sph droplet {name} momentum")


def test_sph_angular_momentum_negative_control() -> None:
    """Negative control: the Morris viscous term (Morris, Fox and Zhu 1997) is not central, so ``L`` drifts.

    The same droplet with ``nu = 0.01`` (``WCSPH``, ``alpha = 0.1``): the linear momentum still holds at
    round-off, and the angular momentum assertion raises ``ToleranceError`` (measured drift 1.74e-2). No
    reference key.
    """
    model = _sph_droplet_model("wcsph", nu=SPH_MORRIS_NU)
    s0 = _sph_droplet()
    s1 = _sph_run(model, s0, SPH_DROPLET_DT, SPH_LONG_STEPS, {})
    _sph_assert_momentum(model, s0, s1, SPH_LONG_STEPS, "sph droplet morris momentum")
    with pytest.raises(ToleranceError):
        _sph_assert_angular(model, s0, s1, SPH_LONG_STEPS, "sph droplet morris angular momentum")


class _SPHNoGravityWall(AbstractSPHWall):
    """Adami dummy wall without its ``g . rho_f x_wf`` term (the P09-C03 negative control; amendment 14)."""

    inner: DummyWall

    def refresh(self, s: SPHState) -> SPHState:
        return s

    def wall_values(self, s: SPHState, pg: PairGeometry, eos: TaitEOS, g: Any) -> WallValues:
        return self.inner.wall_values(s, pg, eos, jnp.zeros_like(g))


def _sph_tank_pressure_error(nx: int, *, g_term: bool) -> float:
    """Every-step mean over ``t in [18, 20] sqrt(H/g)`` of ``rms_f(p_f - rho0 g (H - y_f)) / (rho0 g H)``.

    The run of record of amendment 14 (spike S-TANK): ``hydrostatic_tank_state(nx)``, ``DeltaWCSPH`` (Wendland C2,
    ``alpha = 0.1``, ``delta = 0.1``, ``ops_pair = 120``), ``PredictorKDK``, ``dt = 0.25 h / c0``, run to
    ``t = 20 sqrt(H / g)``; ``g_term = False`` swaps in the wall without its gravity term.
    """
    s0, cfg = hydrostatic_tank_state(nx)
    wall = cfg["wall"] if g_term else _SPHNoGravityWall(inner=cfg["wall"])
    model = DeltaWCSPH(
        kernel=WendlandC2(ndim=2),
        eos=cfg["eos"],
        spec=cfg["spec"],
        h=cfg["h"],
        cap=s0.rho.shape[0],
        alpha=0.1,
        delta=0.1,
        wall=wall,
        ops_pair=120,
    )
    H, rho0, dt = cfg["H"], cfg["rho0"], cfg["dt"]
    g = float(-cfg["g"][1])
    t_unit = math.sqrt(H / g)
    n_steps = math.ceil(SPH_TANK_T_END * t_unit / dt - 1e-9)
    params = {"g": cfg["g"]}
    stepper = PredictorKDK()
    fluid = ~s0.is_wall

    @jax.jit
    def run(s: SPHState) -> tuple[SPHState, Any]:
        ss = stepper.init(model, s, 0.0, dt, params)

        def body(c: Any, k: Any) -> tuple[Any, Any]:
            s, ss = c
            s, ss = stepper.step(model, s, ss, k * dt, dt, params)
            y = s.particles.positions[:, 1]
            dp = jnp.where(fluid, model.eos.pressure(s.rho) - rho0 * g * (H - y), 0.0)
            return (s, ss), jnp.sqrt(jnp.sum(dp**2) / jnp.sum(fluid)) / (rho0 * g * H)

        (s, _), err = jax.lax.scan(body, (s, ss), jnp.arange(n_steps))
        return s, err

    s1, err = run(s0)
    assert not bool(s1.nl_overflow)
    assert not bool(s1.particles.overflow)
    t = (np.arange(n_steps) + 1) * dt
    window = t >= SPH_TANK_T_AVG * t_unit - 1e-12
    return float(np.asarray(err)[window].mean())


@pytest.mark.slow
def test_sph_hydrostatic_pressure_order() -> None:
    """Hydrostatic tank (Adami, Hu and Adams 2012 wall): the pressure converges to ``rho0 g (H - y)`` at order 1.

    Expected order 1: the free surface sits half a spacing above the top particle row and the kernel is
    truncated within ``2h = 2.6 dx`` of it, an ``O(dx)`` layer. Error: RMS over the fluid of ``p - rho0 g (H - y)``
    over ``rho0 g H``, averaged over every step of ``t in [18, 20] sqrt(H/g)``, at ``nx = 10, 20, 40``;
    ``assert_convergence_order(hs = dx, errs, expected = 1, reference_abs = 1)``. Run of record (amendment 14):
    0.10108, 0.04085, 0.02429, fit 1.029. No reference key.
    """
    hs = [1.0 / nx for nx in SPH_TANK_LEVELS]
    errs = [_sph_tank_pressure_error(nx, g_term=True) for nx in SPH_TANK_LEVELS]
    assert_convergence_order(hs, errs, expected=1.0, reference_abs=1.0, label="sph hydrostatic tank pressure")


@pytest.mark.slow
def test_sph_hydrostatic_no_g_wall_raises() -> None:
    """Negative control: the Adami wall without ``g . rho_f x_wf`` (Adami, Hu and Adams 2012, eq. 27) fails the gate.

    The same three tank runs with the gravity term of the wall pressure removed; the pressure error stalls near
    0.6 (amendment 14: 0.6395, 0.5676, 0.5768, fit 0.075, not monotone), so the same
    ``assert_convergence_order`` raises ``ToleranceError``. No reference key.
    """
    hs = [1.0 / nx for nx in SPH_TANK_LEVELS]
    errs = [_sph_tank_pressure_error(nx, g_term=False) for nx in SPH_TANK_LEVELS]
    with pytest.raises(ToleranceError):
        assert_convergence_order(hs, errs, expected=1.0, reference_abs=1.0, label="sph hydrostatic tank no-g wall")

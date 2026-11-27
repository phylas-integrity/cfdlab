"""Rotation and reflection equivariance of the compressible rows (criterion P04-C04).

Law: the Euler and Navier-Stokes equations are invariant under the orthogonal group acting on space and velocity
together, so a scheme built from the same one-dimensional flux on every axis of a square (cubic) uniform grid with
symmetric boundary data commutes with the grid symmetries: ``S(g s0) = g S(s0)`` for the time-stepping map ``S``
and every action ``g`` that the model offers (contract docs/design/phase-04.md sections 9.1, 10 and 12 P04-C04,
amendment 12 rule (a)). Checked through ``CATALOG["rotation_reflection"]``, which asserts the equivariance defect
per leaf with ``assert_array_roundoff`` at ``n_ops = n_steps x ops_per_step`` and scale ``max |g(s1)|``, and raises
``ValueError`` for an action that does not move the initial state. No reference key is used: the check compares the
scheme with itself.

References
----------
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer, chapter 3
  (rotational invariance of the Euler equations). doi:10.1007/b79761
"""

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float

from cfdlab import registry
from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.bc import SlipWall
from cfdlab.compressible.cases import (
    SMOKE_CFL,
    SMOKE_GAMMA,
    SMOKE_GAS_CONSTANT,
    compressible_objective,
    fixed_dt_case,
)
from cfdlab.compressible.eos import primitive_to_conserved
from cfdlab.compressible.models import AbstractCompressibleModel
from cfdlab.compressible.semidiscrete import FiniteVolumeND
from cfdlab.core.interfaces import Case, SolverEntry
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux, Rusanov
from cfdlab.testing.invariants import CATALOG, run_case
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, roundoff_atol

pytestmark = pytest.mark.invariants

N_ROWS = 5
N_TABLE = 8
ACTIONS = {
    2: ("reflect0", "reflect1", "rotate01", "swap01"),
    3: ("reflect0", "reflect1", "reflect2", "rotate01", "rotate12", "swap02"),
}
# Discontinuous cases (section 12 P04-C04): cells per axis and step count per dimension.
DISC_SHAPE = {2: (32, 32), 3: (16, 16, 16)}
DISC_STEPS = {2: 40, 3: 20}


def compressible_rows(**filters: Any) -> tuple[SolverEntry, ...]:
    """Return the ``fv`` registry rows whose key contains ``.compressible.`` (section 12 selection helper)."""
    return tuple(e for e in registry.select(family="fv", **filters) if ".compressible." in e.metadata.key)


ROWS = compressible_rows()
EULER_ROWS = tuple(e for e in ROWS if ".euler." in e.metadata.key)


def _ndim(entry: SolverEntry) -> int:
    return 3 if entry.metadata.key.startswith("fv3d.") else 2


def riemann_data(model: AbstractCompressibleModel, seed: int = 0) -> Float[Array, "*n ncomp"]:
    """Return piecewise-constant conserved data with planar jumps at different positions per axis.

    A table of 8 admissible primitive states is drawn with ``numpy.random.default_rng(seed)`` (``rho`` in ``[0.5,
    2]``, ``v_d`` in ``[-0.5, 0.5]``, ``p`` in ``[0.3, 2]``); cell ``i`` takes row ``(sum_d (d + 1) [x_d > 0.3 +
    0.1 d]) mod 8`` at its centre, so no group action maps the data to themselves.
    """
    grid = model.scheme.grid
    dim = grid.ndim
    rng = np.random.default_rng(seed)
    rho = rng.uniform(0.5, 2.0, N_TABLE)
    vel = rng.uniform(-0.5, 0.5, (N_TABLE, dim))
    p = rng.uniform(0.3, 2.0, N_TABLE)
    table = np.concatenate([rho[:, None], vel, p[:, None]], axis=1)
    x = np.asarray(grid.coordinates("cell"))
    index = sum((d + 1) * (x[..., d] > 0.3 + 0.1 * d).astype(int) for d in range(dim)) % N_TABLE
    w = jnp.asarray(table[index])
    return primitive_to_conserved(model.scheme.law.eos, w)


def _discontinuous_case(entry: SolverEntry, wall: str) -> Case:
    """Periodic or slip-wall unit square/cube with ``riemann_data`` and exactly ``DISC_STEPS[D]`` steps at ``cfl``."""
    dim = _ndim(entry)
    rule = Periodic() if wall == "periodic" else SlipWall()
    model = entry.factory(
        shape=DISC_SHAPE[dim],
        lower=(0.0,) * dim,
        upper=(1.0,) * dim,
        rules=tuple((rule, rule) for _ in range(dim)),
        gamma=SMOKE_GAMMA,
        gas_constant=SMOKE_GAS_CONSTANT,
    )
    assert isinstance(model, AbstractCompressibleModel)
    state0 = riemann_data(model)
    dt0 = SMOKE_CFL * float(model.max_stable_dt(state0, {}))
    case = fixed_dt_case(model, state0, t_end=DISC_STEPS[dim] * dt0, cfl=SMOKE_CFL)
    assert case.n_steps == DISC_STEPS[dim], f"step rule gave {case.n_steps} steps, expected {DISC_STEPS[dim]}"
    return case


def test_compressible_rows_count() -> None:
    """Selection sanity for the P04-C04 parametrizations: five compressible rows, three of them Euler rows."""
    assert len(ROWS) == N_ROWS
    assert len(EULER_ROWS) == 3


@pytest.mark.parametrize("entry", ROWS, ids=[e.metadata.key for e in ROWS])
def test_symmetry_compressible_smoke(entry: SolverEntry) -> None:
    """Rotation/reflection equivariance (orthogonal invariance of the Euler/NS equations) on the smoke case.

    One SSPRK3 step on the periodic ``(16, 16)`` square or ``(4, 4, 4)`` cube (section 14.2) over the actions of
    section 9.1. Tolerance ``10 gamma(n_ops) x scale``: 2D Euler ``n_ops = 652800`` (``7.25e-10 x scale``), 3D Euler
    ``360000`` (``4.0e-10 x scale``), NS rows twice these. No reference key.
    """
    case = entry.smoke_case()
    assert isinstance(case.model, AbstractCompressibleModel)
    names = tuple(name for name, _ in case.model.symmetry_actions())
    assert names == ACTIONS[_ndim(entry)]
    CATALOG["rotation_reflection"](entry, case)


def _zs_slipwall_slow(entry: SolverEntry, wall: str) -> tuple[Any, ...]:
    """Slow mark for the Zhang-Shu slip-wall case only (idle re-time file budget of 60 s)."""
    return (pytest.mark.slow,) if ".muscl_vanleer_zs." in entry.metadata.key and wall == "slipwall" else ()


DISC_CASES = [
    pytest.param(e, wall, id=f"{e.metadata.key}-{wall}", marks=_zs_slipwall_slow(e, wall))
    for e in EULER_ROWS
    for wall in (("periodic", "slipwall") if _ndim(e) == 2 else ("periodic",))
]


@pytest.mark.parametrize(("entry", "wall"), DISC_CASES)
def test_symmetry_compressible_discontinuous(entry: SolverEntry, wall: str) -> None:
    """Rotation/reflection equivariance (orthogonal invariance of the Euler equations) on discontinuous data.

    ``riemann_data`` on the periodic ``(32, 32)`` square, 40 steps (2D, also a ``SlipWall`` box), and the periodic
    ``(16, 16, 16)`` cube, 20 steps (3D), ``cfl = 0.4`` through ``fixed_dt_case``. Tolerances ``10 gamma(40 x
    2534400) x scale`` (2D) and ``10 gamma(20 x 19584000) x scale`` (3D). No reference key.
    """
    case = _discontinuous_case(entry, wall)
    assert isinstance(case.model, AbstractCompressibleModel)
    names = tuple(name for name, _ in case.model.symmetry_actions())
    assert names == ACTIONS[_ndim(entry)]
    CATALOG["rotation_reflection"](entry, case)


NEGATIVE_CONTROL_FACTOR = 1000
BIASED_KEY = "fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3"
BIASED_STEPS = 8


class _BiasedFV(FiniteVolumeND):
    """Test-local scheme: the injected flux (``HLLC``) along axis 0, ``transverse`` (``Rusanov``) along axis 1."""

    transverse: AbstractNumericalFlux

    def sweep_fluxes(self, padded: Float[Array, "*m ncomp"], axis: int) -> Float[Array, "*f ncomp"]:
        if axis == 0:
            return super().sweep_fluxes(padded, axis)
        other = FiniteVolumeND(
            self.law,
            self.reconstruction,
            self.transverse,
            self.grid,
            self.bc,
            self.variables,
            self.viscous,
            self.positivity,
        )
        return other.sweep_fluxes(padded, axis)


def _biased_case() -> Case:
    """Smoke data of the 2D Euler row, 8 SSPRK3 steps of the smoke ``dt``, axis 1 swept with ``Rusanov``."""
    entry = next(e for e in ROWS if e.metadata.key == BIASED_KEY)
    smoke = entry.smoke_case()
    assert isinstance(smoke.model, AbstractCompressibleModel)
    s = smoke.model.scheme
    biased = _BiasedFV(s.law, s.reconstruction, s.flux, s.grid, s.bc, s.variables, s.viscous, s.positivity, Rusanov())
    model = eqx.tree_at(lambda m: m.scheme, smoke.model, biased)
    objective = compressible_objective(
        model, smoke.stepper, smoke.dt, BIASED_STEPS, smoke.params, checkpoint_inner=True
    )
    return Case(model, smoke.stepper, smoke.state0, smoke.params, smoke.dt, BIASED_STEPS, objective)


def test_biased_scheme_breaks_symmetry_compressible() -> None:
    """Negative control of the orthogonal-invariance check (P04-C04): an axis-biased scheme is not equivariant.

    A test-local 2D Euler scheme with ``HLLC`` along axis 0 and ``Rusanov`` along axis 1 (same MUSCL van Leer
    reconstruction, smoke data of ``fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3``, 8 steps). ``rotate01`` and
    ``swap01`` exchange the axes, so ``S(g s0) = g S(s0)`` must fail: each raises ``ToleranceError`` with a defect at
    least ``NEGATIVE_CONTROL_FACTOR = 1000`` times its tolerance ``10 gamma(8 x 652800) x scale``; ``reflect0``
    keeps each axis's flux and still passes at round-off. Prototype: 1.977e-2 against 1.8e-8 (scale 3.251), and
    1.8e-15 for ``reflect0``. No reference key.
    """
    case = _biased_case()
    model = case.model
    assert isinstance(model, AbstractCompressibleModel)
    actions = dict(model.symmetry_actions())
    n_ops = case.n_steps * model.ops_per_step()
    s1 = run_case(case)
    for name in ("rotate01", "swap01"):
        g = actions[name]
        got, want = np.asarray(run_case(case, state0=g(case.state0))), np.asarray(g(s1))
        tol = roundoff_atol(n_ops, float(np.max(np.abs(want))), want.dtype)
        defect = float(np.max(np.abs(got - want)))
        with pytest.raises(ToleranceError):
            assert_array_roundoff(got, want, n_ops=n_ops, dtype=want.dtype, label=f"biased:{name}")
        assert defect >= NEGATIVE_CONTROL_FACTOR * tol, f"{name}: defect {defect:.3e} < 1000 x tol {tol:.3e}"
    g = actions["reflect0"]
    got, want = np.asarray(run_case(case, state0=g(case.state0))), np.asarray(g(s1))
    assert_array_roundoff(got, want, n_ops=n_ops, dtype=want.dtype, label="biased:reflect0")

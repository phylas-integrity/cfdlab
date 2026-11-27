"""P05-C01: the MAC projection is a W-orthogonal projector onto discretely solenoidal fields.

Contract docs/design/phase-05.md section 10, P05-C01 (decision 2: the inner product weight is ``prod h``).
Discrete Helmholtz-Hodge decomposition of Chorin (1968), doi:10.1090/S0025-5718-1968-0242392-2, on the
Harlow-Welch (1965) MAC grid, doi:10.1063/1.1761178.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution, PyTree
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.projection import MACProjection, face_weights, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.multigrid import MultigridSolver
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

MG_RTOL = 1.0e-10
MG_ATOL = 0.0
MG_MAX_CYCLES = 50
GAUGE_SHIFT = 3.7
NEGATIVE_FACTOR = 1000.0

_PER = [(True, True), (False, False), (True, False)]
CONFIGS = [
    *[((32, 24), (1.0, 0.75), p) for p in _PER],
    *[((64, 48), (1.0, 0.75), p) for p in _PER],
    *[((64, 64), (1.0, 0.75), p) for p in _PER],
    ((16, 12, 8), (1.0, 0.75, 0.5), (True, True, True)),
    ((16, 12, 8), (1.0, 0.75, 0.5), (False, False, False)),
]
MG_CONFIGS = [c for c in CONFIGS if c[0] == (64, 64)]


def _id(c):
    shape, _, per = c
    return "x".join(map(str, shape)) + "-" + "".join("T" if p else "F" for p in per)


def _grid(c):
    shape, upper, per = c
    return StaggeredGrid(shape=shape, lower=(0.0,) * len(shape), upper=upper, periodic=per, halo=1)


def _fft(c):
    g = _grid(c)
    pb = poisson_problem_for(g)
    return MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))


def _mg(c):
    g = _grid(c)
    pb = poisson_problem_for(g)
    solver = MultigridSolver(pb, rtol=MG_RTOL, atol=MG_ATOL, max_cycles=MG_MAX_CYCLES)
    return MACProjection(grid=g, problem=pb, solver=solver)


def _random(g, seed):
    """Random face field with boundary-data faces zero (jax.random.key(seed))."""
    ws = face_weights(g)
    keys = jax.random.split(jax.random.key(seed), g.ndim)
    return tuple(
        jnp.where(w > 0, jax.random.normal(k, w.shape, jnp.float64), 0.0) for k, w in zip(keys, ws, strict=True)
    )


def _n_solve(g):
    """Dependent chain of one transform-based solve, ``4 ceil(log2 N_cells) + 8`` (contract 2.2)."""
    return 4 * math.ceil(math.log2(math.prod(g.shape))) + 8


def _n_faces(g):
    return sum(int(w.size) for w in face_weights(g))


def _div_scale(g, u):
    """``max_i sum_d (|u_{d,i+1}| + |u_{d,i}|) / h_d``: summed term magnitudes of the divergence."""
    total = jnp.zeros(g.shape)
    for d, ud in enumerate(u):
        a = jnp.abs(ud)
        if g.periodic[d]:
            s = jnp.roll(a, -1, axis=d) + a
        else:
            n = a.shape[d]
            s = jnp.take(a, jnp.arange(1, n), axis=d) + jnp.take(a, jnp.arange(0, n - 1), axis=d)
        total = total + s / g.spacing[d]
    return float(jnp.max(total))


def _flat(u):
    return np.concatenate([np.asarray(a).ravel() for a in u])


class ShiftedSolver(AbstractLinearSolver):
    """Test-local solver returning the inner solver's value plus a constant (a different gauge of phi)."""

    inner: AbstractLinearSolver
    shift: float = eqx.field(static=True)

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution:
        """Solve with the inner solver and add ``shift`` to the value."""
        sol = self.inner.solve(op, b, x0=x0)
        return LinearSolution(
            value=sol.value + self.shift,
            num_steps=sol.num_steps,
            residual_norm=sol.residual_norm,
            converged=sol.converged,
        )


@pytest.mark.parametrize("config", CONFIGS, ids=_id)
def test_divergence_free(config):
    """Discrete Helmholtz-Hodge: D P u = 0 to the FFT solve's round-off (scale: summed divergence terms)."""
    proj = _fft(config)
    g = proj.grid
    pu = proj(_random(g, 1)).velocity
    div = float(jnp.max(jnp.abs(proj.divergence(pu))))
    assert_roundoff(div, scale=_div_scale(g, pu), n_ops=_n_solve(g), dtype="float64", label=f"div_free:{_id(config)}")


@pytest.mark.parametrize("config", MG_CONFIGS, ids=_id)
def test_divergence_below_multigrid_tolerance(config):
    """With multigrid, D P u is bounded by the requested normwise tolerance MG_RTOL max |D u| (V(2,2) cycles)."""
    proj = _mg(config)
    g = proj.grid
    u = _random(g, 1)
    res = proj(u)
    assert bool(res.solve.converged)
    div = float(jnp.max(jnp.abs(proj.divergence(res.velocity))))
    bound = MG_RTOL * float(jnp.max(jnp.abs(proj.divergence(u))))
    assert_roundoff(
        max(div - bound, 0.0),
        scale=_div_scale(g, res.velocity),
        n_ops=8,
        dtype="float64",
        label=f"div_mg:{_id(config)}:div={div:.3e}:bound={bound:.3e}",
    )


@pytest.mark.parametrize("config", CONFIGS, ids=_id)
def test_idempotent(config):
    """Projector law P^2 = P to round-off of two solves."""
    proj = _fft(config)
    g = proj.grid
    pu = proj(_random(g, 1)).velocity
    ppu = proj(pu).velocity
    assert_array_roundoff(
        _flat(ppu), _flat(pu), n_ops=2 * _n_solve(g), dtype="float64", label=f"idempotent:{_id(config)}"
    )


@pytest.mark.parametrize("config", CONFIGS, ids=_id)
def test_orthogonal(config):
    """Orthogonal projector: <P u, u - P u>_W = 0 in the prod-h face inner product."""
    proj = _fft(config)
    g = proj.grid
    u = _random(g, 1)
    pu = proj(u).velocity
    qu = tuple(a - b for a, b in zip(u, pu, strict=True))
    val = float(proj.inner(pu, qu))
    scale = float(proj.inner_abs(pu, qu))
    assert_roundoff(val, scale=scale, n_ops=_n_faces(g), dtype="float64", label=f"orthogonal:{_id(config)}")


@pytest.mark.parametrize("config", CONFIGS, ids=_id)
def test_self_adjoint(config):
    """Self-adjointness <P u, w>_W = <u, P w>_W in the prod-h face inner product."""
    proj = _fft(config)
    g = proj.grid
    u, w = _random(g, 1), _random(g, 7)
    pu, pw = proj(u).velocity, proj(w).velocity
    defect = float(proj.inner(pu, w) - proj.inner(u, pw))
    scale = float(proj.inner_abs(pu, w) + proj.inner_abs(u, pw))
    assert_roundoff(
        defect, scale=scale, n_ops=_n_faces(g) + _n_solve(g), dtype="float64", label=f"self_adjoint:{_id(config)}"
    )


@pytest.mark.parametrize("config", MG_CONFIGS, ids=_id)
def test_face_area_weight_is_not_self_adjoint(config):
    """Negative control for decision 2: with face-area weights on unequal spacing, P is not self-adjoint."""
    proj = _fft(config)
    g = proj.grid
    u, w = _random(g, 1), _random(g, 7)
    pu, pw = proj(u).velocity, proj(w).velocity
    masks = face_weights(g)
    areas = tuple(jnp.where(m > 0, g.measure(f"face{d}"), 0.0) for d, m in enumerate(masks))

    def area_inner(a, b):
        return sum(float(jnp.sum(m * x * y)) for m, x, y in zip(areas, a, b, strict=True))

    def area_abs(a, b):
        return sum(float(jnp.sum(jnp.abs(m * x * y))) for m, x, y in zip(areas, a, b, strict=True))

    defect = abs(area_inner(pu, w) - area_inner(u, pw))
    scale = area_abs(pu, w) + area_abs(u, pw)
    floor = NEGATIVE_FACTOR * roundoff_atol(_n_faces(g), scale, "float64")
    assert defect > floor, f"face-area defect {defect:.3e} not above {floor:.3e}"
    with pytest.raises(ToleranceError):
        assert_roundoff(defect, scale=scale, n_ops=_n_faces(g), dtype="float64", label=f"area_weight:{_id(config)}")


@pytest.mark.parametrize("config", CONFIGS, ids=_id)
def test_gauge_invariant(config):
    """Gauge invariance: P does not depend on the additive constant of phi, and G(phi + c) = G phi."""
    proj = _fft(config)
    g = proj.grid
    shifted = MACProjection(grid=g, problem=proj.problem, solver=ShiftedSolver(proj.solver, GAUGE_SHIFT))
    u = _random(g, 1)
    res = proj(u)
    res_s = shifted(u)
    # summed term magnitudes of G(phi + c): (|phi_i + c| + |phi_{i-1} + c|) / h (contract 2.2 scale rule)
    scale = 2.0 * (float(jnp.max(jnp.abs(res.phi))) + GAUGE_SHIFT) / min(g.spacing)
    defect = float(np.max(np.abs(_flat(res_s.velocity) - _flat(res.velocity))))
    assert_roundoff(defect, scale=scale, n_ops=2, dtype="float64", label=f"gauge_P:{_id(config)}")
    gp = proj.gradient(res.phi)
    gc = proj.gradient(res.phi + GAUGE_SHIFT)
    gdef = float(np.max(np.abs(_flat(gc) - _flat(gp))))
    assert_roundoff(gdef, scale=scale, n_ops=2, dtype="float64", label=f"gauge_G:{_id(config)}")


@pytest.mark.parametrize("config", CONFIGS, ids=_id)
def test_gradient_annihilated(config):
    """P G q = 0: discrete gradients are W-orthogonal to the solenoidal subspace and are removed by P."""
    proj = _fft(config)
    g = proj.grid
    q = jax.random.normal(jax.random.key(3), g.shape, jnp.float64)
    gq = proj.gradient(q)
    pgq = proj(gq).velocity
    scale = max(float(jnp.max(jnp.abs(a))) for a in gq)
    defect = float(np.max(np.abs(_flat(pgq))))
    assert_roundoff(defect, scale=scale, n_ops=2 * _n_solve(g), dtype="float64", label=f"pgq:{_id(config)}")


def test_projection_jit_vmap_grad():
    """D4 checklist for P: jit == eager, vmap over two inputs, check_grads (fwd, rev), float32 kept, no retrace."""
    config = CONFIGS[0]
    proj = _fft(config)
    g = proj.grid
    n = 2 * _n_solve(g)
    u, w = _random(g, 1), _random(g, 7)

    def apply(v):
        return proj(v).velocity

    eager = apply(u)
    jitted = eqx.filter_jit(apply)(u)
    assert_array_roundoff(_flat(jitted), _flat(eager), n_ops=n, dtype="float64", label="proj:jit_eager")

    batch = tuple(jnp.stack([a, b]) for a, b in zip(u, w, strict=True))
    vm = jax.vmap(apply)(batch)
    assert_array_roundoff(_flat(tuple(a[1] for a in vm)), _flat(apply(w)), n_ops=n, dtype="float64", label="proj:vmap")
    assert all(a.shape == (2, *b.shape) for a, b in zip(vm, u, strict=True))

    check_grads(eqx.filter_jit(lambda *v: apply(tuple(jnp.asarray(a) for a in v))), u, order=1, modes=["fwd", "rev"])

    u32 = tuple(a.astype(jnp.float32) for a in u)
    out32 = apply(u32)
    assert all(a.dtype == jnp.float32 for a in out32)
    assert proj(u32).phi.dtype == jnp.float32

    @eqx.debug.assert_max_traces(max_traces=1)
    def traced(v):
        return apply(v)

    jt = eqx.filter_jit(traced)
    jt(u)
    jt(w)

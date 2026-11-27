"""Unit tests of cfdlab.incompressible.projection (contract docs/design/phase-05.md sections 4.2 and 8).

The P05-C01 projector laws are in test_projection.py; this file holds hand values, the Poisson twin, the face
weights, validation, solver injection (FFT, multigrid, CG) with check_grads, and the dtype/jit/vmap checklist.
MAC operators of Harlow and Welch (1965), doi:10.1063/1.1761178; projection of Chorin (1968),
doi:10.1090/S0025-5718-1968-0242392-2.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.projection import (
    MACProjection,
    ProjectionResult,
    face_weights,
    poisson_problem_for,
)
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.linalg.multigrid import MultigridSolver
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

MG_RTOL = 1.0e-10
MG_ATOL = 0.0
CG_RTOL = 1.0e-12
CG_ATOL = 0.0


def _grid(shape, periodic, upper=None, halo=1):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return StaggeredGrid(shape=shape, lower=(0.0,) * len(shape), upper=upper, periodic=periodic, halo=halo)


def _fft(g):
    pb = poisson_problem_for(g)
    return MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))


def _random(g, seed, dtype=jnp.float64):
    keys = jax.random.split(jax.random.key(seed), g.ndim)
    return tuple(
        jnp.where(w > 0, jax.random.normal(k, w.shape, dtype), 0.0).astype(dtype)
        for k, w in zip(keys, face_weights(g), strict=True)
    )


def _flat(u):
    return np.concatenate([np.asarray(a).ravel() for a in u])


def _n_solve(g):
    return 4 * math.ceil(math.log2(math.prod(g.shape))) + 8


# --------------------------------------------------------------------------------------------
# hand values
# --------------------------------------------------------------------------------------------


def test_poisson_problem_for_twin_and_kinds():
    """The pressure operator A = -D G lives on the UniformGrid twin: periodic or Neumann kinds, sigma 0."""
    g = _grid((4, 3), (True, False), upper=(2.0, 1.5), halo=2)
    pb = poisson_problem_for(g)
    assert pb.kinds == (("periodic", "periodic"), ("neumann", "neumann"))
    assert (pb.grid.shape, pb.grid.lower, pb.grid.upper, pb.grid.halo, pb.sigma) == (
        (4, 3),
        (0.0, 0.0),
        (2.0, 1.5),
        2,
        0.0,
    )
    assert poisson_problem_for(_grid((4,), (False,), halo=0)).grid.halo == 1


def test_face_weights_hand_values():
    """Face weights are prod h on unknown faces and zero on the boundary-data faces of wall axes."""
    g = _grid((2, 3), (False, True), upper=(1.0, 1.5))
    w0, w1 = face_weights(g)
    assert w0.shape == (3, 3)
    assert w1.shape == (2, 3)
    expect0 = np.zeros((3, 3))
    expect0[1, :] = 0.25
    assert_array_roundoff(w0, expect0, n_ops=1, dtype="float64", label="face_weights:w0")
    assert_array_roundoff(w1, np.full((2, 3), 0.25), n_ops=1, dtype="float64", label="face_weights:w1")


def test_inner_and_inner_abs_hand_values():
    """<a, b>_W = sum w a b over unknown faces; inner_abs sums |w a b| (round-off scale)."""
    g = _grid((2,), (False,), upper=(1.0,))
    proj = _fft(g)
    a = (jnp.array([5.0, 2.0, 7.0]),)
    b = (jnp.array([1.0, -3.0, 1.0]),)
    assert_roundoff(float(proj.inner(a, b)) + 3.0, scale=3.0, n_ops=3, dtype="float64", label="inner:hand")
    assert_roundoff(float(proj.inner_abs(a, b)) - 3.0, scale=3.0, n_ops=3, dtype="float64", label="inner_abs:hand")


def test_divergence_and_gradient_hand_values():
    """D u = (u_{i+1} - u_i)/h and G phi = (phi_i - phi_{i-1})/h with zero wall faces (fd.mac)."""
    g = _grid((3,), (False,), upper=(3.0,))
    proj = _fft(g)
    div = proj.divergence((jnp.array([0.0, 1.0, 3.0, 0.0]),))
    assert_array_roundoff(div, [1.0, 2.0, -3.0], n_ops=2, dtype="float64", label="div:hand")
    (gx,) = proj.gradient(jnp.array([1.0, 4.0, 9.0]))
    assert_array_roundoff(gx, [0.0, 3.0, 5.0, 0.0], n_ops=2, dtype="float64", label="grad:hand")


def test_projection_hand_values_1d():
    """1D: a solenoidal wall field is zero inside; a periodic one is the constant mean (Helmholtz-Hodge)."""
    gw = _grid((4,), (False,))
    res = _fft(gw)((jnp.array([0.0, 1.0, -2.0, 3.0, 0.0]),))
    assert isinstance(res, ProjectionResult)
    assert_roundoff(
        float(jnp.max(jnp.abs(res.velocity[0]))), scale=3.0, n_ops=_n_solve(gw), dtype="float64", label="P:1d_wall"
    )
    gp = _grid((4,), (True,))
    u = jnp.array([1.0, 2.0, 3.0, 6.0])
    res = _fft(gp)((u,))
    assert_array_roundoff(res.velocity[0], np.full(4, 3.0), n_ops=_n_solve(gp), dtype="float64", label="P:1d_per")
    assert res.phi.shape == (4,)


def test_pressure_operator_is_minus_div_grad():
    """A = -D G exactly: PoissonProblem.apply on the twin equals the MAC -div(grad) (homogeneous Neumann walls)."""
    for per in [(True, True), (False, False), (True, False)]:
        g = _grid((6, 5), per, upper=(1.0, 0.75))
        proj = _fft(g)
        phi = jax.random.normal(jax.random.key(2), g.shape, jnp.float64)
        lhs = proj.problem.apply(phi)
        rhs = -proj.divergence(proj.gradient(phi))
        assert_array_roundoff(lhs, rhs, n_ops=8, dtype="float64", label=f"A=-DG:{per}")


def test_incompatible_boundary_data_reports_mean():
    """Nonzero net boundary flux: residual_norm of the original system equals |mean D u| (compatibility)."""
    g = _grid((8, 6), (False, False), upper=(1.0, 0.75))
    proj = _fft(g)
    u0, u1 = _random(g, 4)
    u0 = u0.at[0, :].set(0.5)  # inflow through the low x wall, nothing leaves
    res = proj((u0, u1))
    mean = abs(float(jnp.mean(proj.divergence((u0, u1)))))
    scale = mean + float(jnp.max(jnp.abs(proj.divergence((u0, u1)))))
    assert_roundoff(
        float(res.solve.residual_norm) - mean, scale=scale, n_ops=_n_solve(g), dtype="float64", label="mean_resid"
    )
    assert_array_roundoff(res.velocity[0][0, :], np.full(6, 0.5), n_ops=1, dtype="float64", label="boundary_kept")


# --------------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------------


def _bad_problems():
    g = _grid((8, 8), (True, False))
    twin = poisson_problem_for(g).grid
    other = StaggeredGrid(shape=(8, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    shifted = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(2.0, 1.0), periodic=(True, False), halo=1)
    return g, {
        "kinds": PoissonProblem(grid=twin, kinds=(("periodic", "periodic"), ("dirichlet", "neumann")), sigma=0.0),
        "shape": poisson_problem_for(other),
        "bounds": poisson_problem_for(shifted),
        "sigma": PoissonProblem(grid=twin, kinds=poisson_problem_for(g).kinds, sigma=1.0),
    }


@pytest.mark.parametrize("rule", ["kinds", "shape", "bounds", "sigma"])
def test_invalid_config_raises(rule):
    """MACProjection rejects a problem other than poisson_problem_for(grid) (contract 2.2 ValueError rules)."""
    g, bad = _bad_problems()
    with pytest.raises(ValueError, match="poisson_problem_for"):
        MACProjection(grid=g, problem=bad[rule], solver=FFTPoissonSolver(bad[rule]))


def test_problem_halo_may_differ():
    """The twin's halo is not part of the problem identity: a halo-2 twin is accepted."""
    g = _grid((8, 8), (True, False))
    pb = PoissonProblem(
        grid=poisson_problem_for(_grid((8, 8), (True, False), halo=2)).grid,
        kinds=poisson_problem_for(g).kinds,
        sigma=0.0,
    )
    assert MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb)).problem.grid.halo == 2


def test_component_checks_raise():
    """Wrong component count or face shape raises ValueError in every method."""
    g = _grid((4, 3), (True, False))
    proj = _fft(g)
    u = _random(g, 0)
    with pytest.raises(ValueError, match="face components"):
        proj(u[:1])
    with pytest.raises(ValueError, match="component 1 has shape"):
        proj.inner(u, (u[0], u[0]))
    with pytest.raises(ValueError, match="component 0 has shape"):
        proj.divergence((u[1], u[1]))
    with pytest.raises(ValueError, match="phi has shape"):
        proj.gradient(jnp.zeros((3, 4)))


# --------------------------------------------------------------------------------------------
# solver injection and AD
# --------------------------------------------------------------------------------------------


def _solvers(g):
    pb = poisson_problem_for(g)
    return {
        "fft": FFTPoissonSolver(pb),
        "multigrid": MultigridSolver(pb, rtol=MG_RTOL, atol=MG_ATOL, max_cycles=50),
        "cg": CG(rtol=CG_RTOL, atol=CG_ATOL),
    }


@pytest.mark.parametrize("name", ["fft", "multigrid", "cg"])
def test_check_grads_through_injected_solver(name):
    """P is linear; forward and reverse derivatives through each injected solver pass check_grads (contract 8)."""
    g = _grid((8, 8), (False, True), upper=(1.0, 0.75))
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=_solvers(g)[name])
    u = _random(g, 5)
    fn = eqx.filter_jit(lambda *v: proj(tuple(jnp.asarray(a) for a in v)).velocity)
    check_grads(fn, u, order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", ["multigrid", "cg"])
def test_iterative_solvers_reach_divergence_tolerance(name):
    """Iterative solves: D P u is below the requested normwise tolerance times max |D u| (plus round-off)."""
    g = _grid((8, 8), (False, True), upper=(1.0, 0.75))
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=_solvers(g)[name])
    u = _random(g, 5)
    res = proj(u)
    assert bool(res.solve.converged)
    rtol = MG_RTOL if name == "multigrid" else CG_RTOL
    div = float(jnp.max(jnp.abs(proj.divergence(res.velocity))))
    du = float(jnp.max(jnp.abs(proj.divergence(u))))
    scale = 2.0 * max(float(jnp.max(jnp.abs(a))) for a in res.velocity) * sum(1.0 / h for h in g.spacing)
    assert_roundoff(max(div - rtol * du, 0.0), scale=scale, n_ops=8, dtype="float64", label=f"{name}:div_tol")


def test_x0_is_passed_to_solver():
    """A warm start x0 = phi makes the multigrid solve take zero cycles (x0 reaches the injected solver)."""
    g = _grid((16, 16), (True, True))
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=_solvers(g)["multigrid"])
    u = _random(g, 6)
    first = proj(u)
    assert int(first.solve.num_steps) > 0
    again = proj(u, x0=first.phi)
    assert int(again.solve.num_steps) == 0


# --------------------------------------------------------------------------------------------
# checklist: dtype, jit, vmap, retrace
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved(dtype):
    """float32 inputs stay float32 and float64 stay float64 through every public function."""
    g = _grid((8, 6), (True, False), upper=(1.0, 0.75))
    proj = _fft(g)
    u = _random(g, 1, dtype)
    res = proj(u)
    assert all(a.dtype == dtype for a in res.velocity)
    assert res.phi.dtype == dtype
    assert proj.divergence(u).dtype == dtype
    assert all(a.dtype == dtype for a in proj.gradient(res.phi))
    assert proj.inner(u, u).dtype == dtype
    assert proj.inner_abs(u, u).dtype == dtype
    assert res.solve.residual_norm.dtype == dtype


def test_jit_vmap_eager_agree_inner_divergence():
    """Jit and vmap of divergence, gradient and inner agree with eager evaluation."""
    g = _grid((8, 6), (False, False), upper=(1.0, 0.75))
    proj = _fft(g)
    u, w = _random(g, 1), _random(g, 2)
    batch = tuple(jnp.stack([a, b]) for a, b in zip(u, w, strict=True))
    vdiv = jax.vmap(proj.divergence)(batch)
    assert vdiv.shape == (2, 8, 6)
    assert_array_roundoff(vdiv[1], proj.divergence(w), n_ops=4, dtype="float64", label="vmap:div")
    assert_array_roundoff(
        eqx.filter_jit(proj.divergence)(u), proj.divergence(u), n_ops=4, dtype="float64", label="jit:div"
    )
    vin = jax.vmap(proj.inner)(batch, batch)
    n = sum(int(a.size) for a in u)
    assert_array_roundoff(vin[0], proj.inner(u, u), n_ops=n, dtype="float64", label="vmap:inner")
    assert_array_roundoff(
        eqx.filter_jit(proj.inner)(u, w), proj.inner(u, w), n_ops=n, dtype="float64", label="jit:inner"
    )
    phi = jax.random.normal(jax.random.key(9), g.shape, jnp.float64)
    assert_array_roundoff(
        _flat(eqx.filter_jit(proj.gradient)(phi)), _flat(proj.gradient(phi)), n_ops=2, dtype="float64", label="jit:grad"
    )


def test_no_retrace_inner():
    """Repeated jitted inner calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid((8, 6), (True, False), upper=(1.0, 0.75))
    proj = _fft(g)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a, b):
        return proj.inner(a, b) + proj.inner_abs(a, b)

    f(_random(g, 1), _random(g, 2))
    f(_random(g, 3), _random(g, 4))

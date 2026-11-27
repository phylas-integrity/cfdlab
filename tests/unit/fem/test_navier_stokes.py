"""Unit tests for cfdlab.fem.navier_stokes: SUPG/PSPG steady Navier-Stokes, P1-P1 (contract sections 3.9 and 9).

Tezduyar 1991 (SUPG/PSPG for incompressible flow), Hughes, Franca and Balestra 1986 (PSPG). The D4 checklist:
hand values of ``tau`` (``u = 0`` and a uniform field), consistency on the exact linear solution (section 9 row
``test_supg_pspg_consistency``), the Newton solve on that solution (section 9 row
``test_solve_exact_linear_solution``, open question 6), dtypes, jit, vmap, check_grads, retracing and the
ValueError rules.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractNonlinearSolver
from cfdlab.fem.navier_stokes import StabilizedNavierStokes
from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.stokes import StokesSolution
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.sparse_direct import SparseDirect
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

U0 = np.array([1.0, 0.5])
G = np.array([[0.3, -0.4], [0.2, -0.3]])  # tr G = 0
PC = np.array([0.6, -0.25, 0.1])  # p = 0.6 x - 0.25 y + 0.1
N_LOC = 3
NEWTON_RTOL, NEWTON_ATOL, MAX_STEPS = 1e-12, 1e-14, 20  # solver settings (section 9), not assertion tolerances


def _u_exact(x):
    u0, g = jnp.asarray(U0, dtype=x.dtype), jnp.asarray(G, dtype=x.dtype)
    return u0 + jnp.einsum("id,...d->...i", g, x)


def _p_exact(x):
    return PC[0] * x[..., 0] + PC[1] * x[..., 1] + PC[2]


def _forcing(x):
    """``f = (u . grad) u + grad p`` (``Lap u = 0`` for linear ``u``)."""
    g = jnp.asarray(G, dtype=x.dtype)
    grad_p = jnp.broadcast_to(jnp.asarray(PC[:2], dtype=x.dtype), x.shape)
    return jnp.einsum("...d,id->...i", _u_exact(x), g) + grad_p


PARAMS = {"f": _forcing, "g": _u_exact}


def _mesh(kind="unstructured", dtype=jnp.float64):
    mesh = (
        red_refine(delaunay_box_mesh(6, 14, 3))
        if kind == "unstructured"
        else structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
    )
    return eqx.tree_at(lambda m: m.nodes, mesh, mesh.nodes.astype(dtype))


def _problem(nu, kind="unstructured", dtype=jnp.float64):
    mesh = _mesh(kind, dtype)
    return StabilizedNavierStokes(FunctionSpace(mesh, 1, components=2), FunctionSpace(mesh, 1), nu)


def _exact_dofs(prob):
    u = prob.velocity.interpolate(_u_exact)
    p = prob.pressure.interpolate(_p_exact)
    return u, p


def _row_scale(prob, u, p, params):
    """Per row, the summed magnitudes of the residual's terms (per quadrature point and element)."""
    terms = prob._element_terms(jnp.concatenate([u, p]), params)
    return np.asarray(prob._assemble(jnp.sum(jnp.abs(terms), axis=(0, 2))))


def test_tau_hand_value():
    """``tau_K = ((2 |u|_K / h_K)^2 + (4 nu / h_K^2)^2)^{-1/2}`` (Tezduyar 1991): ``u = 0`` gives ``h^2 / (4 nu)``.

    A uniform ``u = (3, 4)`` (``|u| = 5``) gives ``((10 / h)^2 + (4 nu / h^2)^2)^{-1/2}``; ``h_K = sqrt(2 |K|)``,
    which is ``1/2`` on the 2 x 2 structured mesh. n_ops = 8.
    """
    prob = _problem(0.1, "structured")
    h = 0.5
    t0 = np.asarray(prob.tau(jnp.zeros(prob.velocity.dofmap.n_dofs * 2)))
    assert t0.shape == (prob.velocity.cells.shape[0],)
    assert_array_roundoff(t0, np.full(t0.shape, h**2 / 0.4), n_ops=8, dtype="float64", label="ns.tau.zero")
    u = jnp.tile(jnp.array([3.0, 4.0]), prob.velocity.dofmap.n_dofs)
    want = ((10.0 / h) ** 2 + (0.4 / h**2) ** 2) ** -0.5
    assert_array_roundoff(prob.tau(u), np.full(t0.shape, want), n_ops=8, dtype="float64", label="ns.tau.uniform")


@pytest.mark.parametrize("nu", [1e-1, 1e-4])
def test_supg_pspg_consistency(nu):
    """Consistency (Tezduyar 1991): the exact linear solution of steady Navier-Stokes has a zero residual.

    ``u = u0 + G x`` (``tr G = 0``) and ``p`` linear make every interior momentum row and every continuity row
    vanish, since the strong residual ``r_m = 0`` pointwise.

    ``f = (u . grad) u + grad p``, unstructured 200 cells. Per row: ``assert_roundoff(|r_i|, scale_i, n_ops =
    4 n_loc = 12)`` at the worst row ``i`` (largest ``|r_i| / scale_i``), ``scale_i`` the summed magnitudes of the
    residual's terms (6.6e-4 to 4.7e-3: they carry the cell areas).
    Boundary momentum rows carry the natural boundary term and are excluded.
    """
    prob = _problem(nu)
    u, p = _exact_dofs(prob)
    ru, rp = prob.residual(u, p, PARAMS)
    r = np.abs(np.concatenate([np.asarray(ru), np.asarray(rp)]))
    scale = _row_scale(prob, u, p, PARAMS)
    bnd = np.asarray(prob.velocity.dofmap.boundary_dofs)
    n_u2 = u.size
    interior = np.setdiff1d(np.arange(n_u2), np.concatenate([2 * bnd, 2 * bnd + 1]))
    rows = np.concatenate([interior, n_u2 + np.arange(p.size)])
    k = rows[int(np.argmax(r[rows] / scale[rows]))]
    print(f"nu={nu} worst row {k} |r|={r[k]:.3e} scale={scale[k]:.3e} min scale={scale[rows].min():.3e}")
    assert_roundoff(float(r[k]), scale=float(scale[k]), n_ops=4 * N_LOC, dtype="float64", label=f"ns.consistency.{nu}")


_STATS = []


class _RecordingNewton(AbstractNonlinearSolver):
    """Test-local: delegates to ``NewtonSolver.root_with_stats`` and records the statistics (eager calls only)."""

    inner: NewtonSolver

    def root(self, fn, y0, params):
        stats = self.inner.root_with_stats(fn, y0, params)
        _STATS.append(stats)
        return stats.value


@pytest.mark.slow
def test_solve_exact_linear_solution():
    """Newton (Phase 02 ``NewtonSolver``, optimistix with ``ImplicitAdjoint``) reproduces the exact linear solution.

    nu = 1e-1, unstructured 200 cells, zero start, Dirichlet velocity ``g = u_exact`` on the boundary, pressure dof 0
    pinned and the mean removed. Newton settings: relative tolerance 1e-12, absolute 1e-14, max_steps 20 (solver
    settings, not assertion tolerances), inner Newton systems by ``DenseLU``; stopping rule: after the optimistix
    Cauchy test passes, ``solve`` takes one further Newton step whose linear system is solved by the injected
    ``SparseDirect`` (re-valued with the Jacobian's CSR values at the iterate). Asserted: (a) the free residual at the
    returned iterate at round-off, scale = max_i (summed |terms| of row i), n_ops = 4 n_loc = 12; (b) the forward
    error against ``rtol max|(u, p)| + atol + roundoff_atol(2 max_row_nnz, s_fwd)`` with ``s_fwd = ||J^-1||_inf
    max_i scale_i`` (section 2.2, J the final Newton Jacobian in float64 NumPy); (c) converged within max_steps.
    """
    _STATS.clear()
    prob = _problem(0.1)
    newton = NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=MAX_STEPS,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=False,
    )
    linear = SparseDirect(prob._pattern, jnp.zeros(prob._pattern.nnz))
    sol = prob.solve(PARAMS, _RecordingNewton(newton), linear)
    assert isinstance(sol, StokesSolution)
    (stats,) = _STATS
    steps = int(stats.num_steps)
    assert bool(stats.converged)
    assert steps <= MAX_STEPS
    u = sol.velocity.reshape(-1)
    p_pin = sol.pressure - sol.pressure[0]
    free = np.asarray(prob._constraint.free())
    y = jnp.concatenate([u, p_pin])[free]
    r = np.asarray(prob._free_residual(y, PARAMS))
    scale = _row_scale(prob, u, p_pin, PARAMS)[free]
    assert_roundoff(
        float(np.max(np.abs(r))), scale=float(np.max(scale)), n_ops=4 * N_LOC, dtype="float64", label="ns.solve.res"
    )
    jac = np.asarray(jax.jacfwd(lambda v: prob._free_residual(v, PARAMS))(y), dtype=np.float64)
    s_fwd = float(np.max(np.sum(np.abs(np.linalg.inv(jac)), axis=1))) * float(np.max(scale))
    nnz = int(np.max(np.count_nonzero(jac, axis=1)))
    ue, pe = _exact_dofs(prob)
    m = np.asarray(prob.pressure.measure("dof"))
    pe = np.asarray(pe) - float(m @ np.asarray(pe)) / float(np.sum(m))
    got = np.concatenate([np.asarray(u), np.asarray(sol.pressure)])
    want = np.concatenate([np.asarray(ue), pe])
    err = float(np.max(np.abs(got - want)))
    mag = float(np.max(np.abs(got)))
    bound = NEWTON_RTOL * mag + NEWTON_ATOL + roundoff_atol(2 * nnz, s_fwd, "float64")
    update = float(np.max(np.abs(np.asarray(sol.solve.value))))
    print(
        f"steps={steps} res={np.max(np.abs(r)):.3e} res_scale={np.max(scale):.3e} err={err:.3e} mag={mag:.3e} "
        f"s_fwd={s_fwd:.3e} nnz={nnz} bound={bound:.3e} extra_update={update:.3e} stats_res={stats.residual_norm:.3e}"
    )
    assert_positive([bound - err], scale=mag, label="ns.solve.forward")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too) in residual and tau; jit equals eager."""
    prob = _problem(0.1, "structured", dtype)
    u = jnp.linspace(-1.0, 1.0, prob.velocity.dofmap.n_dofs * 2, dtype=dtype)
    p = jnp.linspace(0.0, 1.0, prob.pressure.dofmap.n_dofs, dtype=dtype)
    ru, rp = prob.residual(u, p, PARAMS)
    assert ru.dtype == rp.dtype == prob.tau(u).dtype == dtype
    assert ru.shape == u.shape
    assert rp.shape == p.shape

    @eqx.filter_jit
    def run(pr, a, b):
        return pr.residual(a, b, PARAMS)

    tag = np.dtype(dtype).name
    ju, jp = run(prob, u, p)
    assert_array_roundoff(ju, ru, n_ops=200, dtype=tag, label=f"ns.jit.u.{tag}")
    assert_array_roundoff(jp, rp, n_ops=200, dtype=tag, label=f"ns.jit.p.{tag}")


def test_vmap_residual():
    """``jax.vmap`` over a batch of states equals the per-state residuals (n_ops = 200)."""
    prob = _problem(0.1, "structured")
    us = jax.random.normal(jax.random.key(0), (3, prob.velocity.dofmap.n_dofs * 2))
    ps = jax.random.normal(jax.random.key(1), (3, prob.pressure.dofmap.n_dofs))
    bu, bp = jax.vmap(lambda a, b: prob.residual(a, b, PARAMS))(us, ps)
    for i in range(3):
        ru, rp = prob.residual(us[i], ps[i], PARAMS)
        assert_array_roundoff(bu[i], ru, n_ops=200, dtype="float64", label="ns.vmap.u")
        assert_array_roundoff(bp[i], rp, n_ops=200, dtype="float64", label="ns.vmap.p")


def test_check_grads_residual():
    """The residual is smooth in (u, p) away from ``u = 0`` and in the node coordinates: check_grads order 1."""
    prob = _problem(0.1, "structured")

    def res(u, p, nodes):
        pr = eqx.tree_at(lambda q: (q.velocity.mesh.nodes, q.pressure.mesh.nodes), prob, (nodes, nodes))
        return jnp.concatenate(pr.residual(u, p, PARAMS))

    u = 1.0 + jax.random.normal(jax.random.key(0), (prob.velocity.dofmap.n_dofs * 2,))
    p = jax.random.normal(jax.random.key(1), (prob.pressure.dofmap.n_dofs,))
    check_grads(jax.jit(res), (u, p, prob.velocity.mesh.nodes), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted residual calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    prob = _problem(0.1, "structured")

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(pr, a, b):
        return pr.residual(a, b, PARAMS)

    u = jnp.ones(prob.velocity.dofmap.n_dofs * 2)
    p = jnp.ones(prob.pressure.dofmap.n_dofs)
    first, second = run(prob, u, p), run(prob, 2.0 * u, p)
    assert first[0].shape == second[0].shape == u.shape


def test_int_config_accepted():
    """An integer ``nu`` is accepted and stored as a float (section 2.2)."""
    mesh = _mesh("structured")
    prob = StabilizedNavierStokes(FunctionSpace(mesh, 1, components=2), FunctionSpace(mesh, 1), 1)
    assert isinstance(prob.nu, float)
    assert prob.nu == 1.0


def _spaces(pu=1, cu=2, pp=1, other=False):
    mesh = _mesh("structured")
    pmesh = structured_simplex_mesh((3, 3), (0.0, 0.0), (1.0, 1.0)) if other else mesh
    return FunctionSpace(mesh, pu, components=cu), FunctionSpace(pmesh, pp)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: StabilizedNavierStokes(*_spaces(), 0.0), "nu"),
        (lambda: StabilizedNavierStokes(*_spaces(pu=2), 0.1), "velocity"),
        (lambda: StabilizedNavierStokes(*_spaces(cu=1), 0.1), "velocity"),
        (lambda: StabilizedNavierStokes(*_spaces(pp=2), 0.1), "pressure"),
        (lambda: StabilizedNavierStokes(*_spaces(other=True), 0.1), "mesh"),
    ],
    ids=["nu", "velocity-degree", "velocity-components", "pressure-degree", "mesh"],
)
def test_invalid_config_raises(make, match):
    """Invalid config: nu <= 0, velocity not P1 with 2 components, pressure not P1, unshared meshes raise."""
    with pytest.raises(ValueError, match=match):
        make()

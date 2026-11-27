"""Unit tests for cfdlab.fem.supg: SUPG advection-diffusion on P1 / P2 triangles (contract sections 3.8 and 9).

Brooks and Hughes 1982 (SUPG), Tezduyar and Park 1986 (element length in the flow direction), Christie, Griffiths,
Mitchell and Zienkiewicz 1976 (optimal tau). The D4 checklist: hand values of tau, Galerkin orthogonality on fields
in V_h, the Galerkin limit, exact solves, the CSR values of ``sparse_direct``, dtypes, jit, vmap, check_grads,
retracing and the ValueError rules.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps
from jax.test_util import check_grads

from cfdlab.fem.forms import DiffusionForm, LoadForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.supg import AdvectionDiffusionSUPG
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _space(p, shape=(8, 8), dtype=jnp.float64):
    mesh = structured_simplex_mesh(shape, (0.0, 0.0), (1.0, 1.0))
    mesh = eqx.tree_at(lambda m: m.nodes, mesh, mesh.nodes.astype(dtype))
    return FunctionSpace(mesh, p)


def _beta(x):
    return jnp.stack([1.0 + 0.3 * x[..., 1], -0.5 + 0.2 * x[..., 0]], axis=-1)


def _field(p):
    """Return (u, grad u, Lap u) of the patch fields: linear (P1) and quadratic (P2), both in V_h."""

    def u(x):
        lin = 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]
        quad = 0.8 * x[..., 0] ** 2 - 1.1 * x[..., 0] * x[..., 1] + 0.6 * x[..., 1] ** 2
        return lin + (quad if p == 2 else 0.0)

    def grad(x):
        gx = 1.7 + (1.6 * x[..., 0] - 1.1 * x[..., 1] if p == 2 else 0.0 * x[..., 0])
        gy = -0.9 + (-1.1 * x[..., 0] + 1.2 * x[..., 1] if p == 2 else 0.0 * x[..., 1])
        return jnp.stack([gx, gy], axis=-1)

    lap = 2.8 if p == 2 else 0.0
    return u, grad, lap


def _params(p, kappa, beta=_beta):
    u, grad, lap = _field(p)

    def f(x):
        return -kappa * lap + jnp.sum(beta(x) * grad(x), axis=-1)

    return {"beta": beta, "f": f, "g": u}


def _dense(problem, params):
    """Assembled full matrix (float64 NumPy, forward only) from the problem's element matrices."""
    em = np.asarray(eqx.filter_jit(lambda pr: pr._form().element_matrices(params))(problem))
    cells = np.asarray(problem.space.cells)
    n = problem.space.dofmap.n_dofs
    rows = np.repeat(cells[:, :, None], cells.shape[1], axis=2).reshape(-1)
    cols = np.repeat(cells[:, None, :], cells.shape[1], axis=1).reshape(-1)
    return sps.coo_matrix((em.reshape(-1), (rows, cols)), shape=(n, n)).toarray()


@pytest.mark.parametrize(
    ("kappa", "expected"),
    [(0.5, 0.5 * (1.0 / np.tanh(1.0) - 1.0)), (1e3, 0.5 * 5e-4 / 3.0), (1e-12, 0.5 * (1.0 - 2e-12))],
    ids=["Pe=1", "series-branch", "Pe=5e11"],
)
def test_tau_hand_value(kappa, expected):
    """Tau of Tezduyar and Park 1986 on the two right triangles of the unit square, beta = (1, 0), P1.

    On both Freudenthal triangles sum_a |beta . grad phi_a| = 2, so h_K = 2 |beta| / 2 = 1 and
    Pe = |beta| h / (2 kappa p) = 1 / (2 kappa); tau = h / (2 |beta| p) (coth Pe - 1/Pe): 0.5 (coth 1 - 1) at
    kappa = 1/2, the series Pe/3 branch below Pe = 1e-3 (kappa = 1e3: tau = 0.5 * 5e-4 / 3), and
    0.5 (1 - 1/Pe) for Pe = 5e11.
    """
    prob = AdvectionDiffusionSUPG(_space(1, shape=(1, 1)), kappa)
    tau = np.asarray(prob.tau({"beta": lambda x: jnp.stack([1.0 + 0 * x[..., 0], 0 * x[..., 0]], axis=-1)}))
    assert tau.shape == (2,)
    assert_roundoff(
        float(np.max(np.abs(tau - expected))), scale=expected, n_ops=20, dtype="float64", label=f"supg.tau.{kappa}"
    )


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("kappa", [1e-1, 1e-6])
def test_galerkin_orthogonality(p, kappa):
    """Consistency of SUPG (Brooks and Hughes 1982): the residual of the interpolant of u in V_h vanishes.

    u linear (P1) or quadratic (P2, so -kappa Lap u_h = -2.8 kappa enters the stabilization), f = -kappa Lap u
    + beta . grad u, beta = (1 + 0.3 y, -0.5 + 0.2 x). Free (interior) rows: assert_roundoff(max_F |r|,
    scale = max_F (|A||u| + |b|), n_ops = 2 max_row_nnz) (section 2.2 rule).
    """
    space = _space(p, shape=(4, 4))
    prob = AdvectionDiffusionSUPG(space, kappa)
    params = _params(p, kappa)
    u = space.interpolate(params["g"])
    r = np.asarray(eqx.filter_jit(lambda pr, v: pr.residual(v, params))(prob, u))
    a = _dense(prob, params)
    b = np.asarray(prob._load(params))
    free = np.setdiff1d(np.arange(space.dofmap.n_dofs), np.asarray(space.dofmap.boundary_dofs))
    terms = (np.abs(a) @ np.abs(np.asarray(u)) + np.abs(b))[free]
    nnz = int(np.max(np.count_nonzero(a, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(r[free]))),
        scale=float(np.max(terms)),
        n_ops=2 * nnz,
        dtype="float64",
        label=f"supg.orthogonality.P{p}.{kappa}",
    )


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("stabilized", [True, False])
def test_zero_advection_is_diffusion(p, stabilized):
    """Galerkin limit: beta = 0 gives tau = 0 and the residual kappa K u - b of DiffusionForm and LoadForm."""
    space = _space(p, shape=(4, 3))
    kappa = 0.7
    params = {"beta": jnp.zeros_like, "f": lambda x: jnp.sin(x[..., 0]) + x[..., 1], "g": None}
    prob = AdvectionDiffusionSUPG(space, kappa, stabilized=stabilized)
    u = jax.random.normal(jax.random.key(0), (space.dofmap.n_dofs,))
    got = prob.residual(u, params)
    want = kappa * DiffusionForm(space).apply(u, None) - LoadForm(space)(params)
    assert bool(jnp.all(prob.tau(params) == 0.0))
    assert_array_roundoff(got, want, n_ops=4 * space.cells.shape[1], dtype="float64", label=f"supg.beta0.P{p}")


def test_stabilization_term_p1():
    """The SUPG term of P1 is sum_K tau_K sum_q w_q (beta . G_qa)(beta . G_qb) (Lap phi = 0 for P1).

    Stabilized minus plain Galerkin element matrices against the same sum built from FunctionSpace.geometry.
    """
    space = _space(1, shape=(5, 4))
    params = _params(1, 1e-2)
    em_s = AdvectionDiffusionSUPG(space, 1e-2)._form().element_matrices(params)
    em_g = AdvectionDiffusionSUPG(space, 1e-2, stabilized=False)._form().element_matrices(params)
    geo = space.geometry()
    bg = jnp.einsum("cqd,cqad->cqa", _beta(geo.x), geo.grads)
    tau = AdvectionDiffusionSUPG(space, 1e-2).tau(params)
    want = jnp.einsum("c,cq,cqa,cqb->cab", tau, geo.weights, bg, bg)
    assert_array_roundoff(em_s - em_g, want, n_ops=4 * geo.weights.shape[1], dtype="float64", label="supg.term.P1")


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("solver", ["sparse", "dense"])
def test_solve_reproduces_field_in_vh(p, solver):
    """Exact solve on V_h: with Dirichlet data of u in V_h and the consistent f, u_h = I_h u = u.

    Forward error against the section 2.2 scale ||A_FF^-1||_inf max_F (|A||u| + |b - A_FC g|), n_ops =
    2 max_row_nnz; SparseDirect (nonsymmetric pattern) and Phase 02 DenseLU.
    """
    space = _space(p, shape=(4, 4))
    kappa = 1e-2
    prob = AdvectionDiffusionSUPG(space, kappa)
    params = _params(p, kappa)
    lin = prob.sparse_direct(params) if solver == "sparse" else DenseLU(throw=True)
    u = np.asarray(prob.solve(params, lin))
    exact = np.asarray(space.interpolate(params["g"]))
    a = _dense(prob, params)
    bnd = np.asarray(space.dofmap.boundary_dofs)
    free = np.setdiff1d(np.arange(space.dofmap.n_dofs), bnd)
    aff = a[np.ix_(free, free)]
    b = np.asarray(prob._load(params))[free] - a[np.ix_(free, bnd)] @ exact[bnd]
    terms = np.abs(aff) @ np.abs(exact[free]) + np.abs(b)
    scale = float(np.max(np.sum(np.abs(np.linalg.inv(aff)), axis=1)) * np.max(terms))
    nnz = int(np.max(np.count_nonzero(a, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(u - exact))), scale=scale, n_ops=2 * nnz, dtype="float64", label=f"supg.solve.P{p}.{solver}"
    )


@pytest.mark.parametrize("p", [1, 2])
def test_sparse_direct_values(p):
    """The CSR values of sparse_direct are the free-free block of the operator (nonsymmetric pattern)."""
    space = _space(p, shape=(4, 4))
    prob = AdvectionDiffusionSUPG(space, 1e-2)
    params = _params(p, 1e-2)
    sd = prob.sparse_direct(params)
    assert not sd.pattern.symmetric
    nf = int(sd.pattern.indptr.shape[0]) - 1
    csr = sps.csr_matrix(
        (np.asarray(sd.values), np.asarray(sd.pattern.indices), np.asarray(sd.pattern.indptr)), (nf, nf)
    )
    dense = np.asarray(prob.operator(params).as_matrix())
    assert_array_roundoff(csr.toarray(), dense, n_ops=2 * space.cells.shape[1], dtype="float64", label=f"supg.csr.P{p}")
    assert float(np.max(np.abs(dense - dense.T))) > 0.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too) in tau and residual; jit equals eager."""
    space = _space(2, shape=(3, 3), dtype=dtype)
    prob = AdvectionDiffusionSUPG(space, 1e-2)
    params = _params(2, 1e-2)
    u = space.interpolate(params["g"])
    tau, r = prob.tau(params), prob.residual(u, params)
    assert tau.dtype == dtype
    assert r.dtype == dtype
    assert u.dtype == dtype

    @eqx.filter_jit
    def run(pr, v):
        return pr.tau(params), pr.residual(v, params)

    tag = np.dtype(dtype).name
    jt, jr = run(prob, u)
    assert_array_roundoff(jt, tau, n_ops=20, dtype=tag, label=f"supg.jit.tau.{tag}")
    assert_array_roundoff(jr, r, n_ops=4 * 6 * 6, dtype=tag, label=f"supg.jit.residual.{tag}")


def test_vmap_residual():
    """The residual batches over coefficient vectors: vmap equals the per-vector loop."""
    space = _space(1, shape=(3, 3))
    prob = AdvectionDiffusionSUPG(space, 1e-1)
    params = _params(1, 1e-1)
    batch = jax.random.normal(jax.random.key(1), (3, space.dofmap.n_dofs))
    out = jax.vmap(lambda v: prob.residual(v, params))(batch)
    assert out.shape == batch.shape
    for k in range(3):
        assert_array_roundoff(out[k], prob.residual(batch[k], params), n_ops=24, dtype="float64", label="supg.vmap")


def test_check_grads_residual():
    """The residual is linear in u and smooth in the advection scale c and the node coordinates: check_grads."""
    space = _space(2, shape=(2, 2))
    nodes0 = space.mesh.nodes
    prob = AdvectionDiffusionSUPG(space, 1e-2)

    def res(u, c, nodes):
        pr = eqx.tree_at(lambda q: q.space.mesh.nodes, prob, nodes)
        params = _params(2, 1e-2, beta=lambda x: c * _beta(x))
        return pr.residual(u, params)

    u = jax.random.normal(jax.random.key(2), (space.dofmap.n_dofs,))
    check_grads(jax.jit(res), (u, jnp.asarray(0.8), nodes0), order=1, modes=("fwd", "rev"))


def test_check_grads_solve():
    """Implicit differentiation of solve through SparseDirect (custom_linear_solve): check_grads in the load."""
    space = _space(1, shape=(4, 4))
    prob = AdvectionDiffusionSUPG(space, 1e-2)

    def objective(a):
        params = {"beta": _beta, "f": lambda x: a * jnp.sin(jnp.pi * x[..., 0]) + 1.0, "g": lambda x: 0.0 * x[..., 0]}
        return jnp.sum(prob.solve(params, prob.sparse_direct(params)) ** 2)

    check_grads(jax.jit(objective), (jnp.asarray(0.7),), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted residual calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    space = _space(1, shape=(3, 3))
    prob = AdvectionDiffusionSUPG(space, 1e-1)
    params = _params(1, 1e-1)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(pr, v):
        return pr.residual(v, params)

    u = jnp.ones(space.dofmap.n_dofs)
    first = run(prob, u)
    second = run(prob, 2.0 * u)
    assert first.shape == second.shape == u.shape


def test_int_config_accepted():
    """An int kappa is accepted and stored as float (beartype hook rule, section 2.2)."""
    prob = AdvectionDiffusionSUPG(_space(1, shape=(2, 2)), 1)
    assert isinstance(prob.kappa, float)
    assert prob.kappa == 1.0
    assert prob.stabilized is True


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: AdvectionDiffusionSUPG(_space(1, shape=(2, 2)), 0.0), "kappa"),
        (lambda: AdvectionDiffusionSUPG(_space(1, shape=(2, 2)), -1e-3), "kappa"),
        (
            lambda: AdvectionDiffusionSUPG(FunctionSpace(structured_quad_mesh((2, 2), (0, 0), (1, 1)), 1), 1e-2),
            "triangle",
        ),
    ],
    ids=["kappa-zero", "kappa-negative", "quadrilateral"],
)
def test_invalid_config_raises(make, match):
    """Invalid config: kappa <= 0 and quadrilateral spaces raise ValueError (section 2.2 table)."""
    with pytest.raises(ValueError, match=match):
        make()

"""Unit tests for cfdlab.fem.poisson: the Poisson problem -div(kappa grad u) = f (contract sections 3.8 and 9).

Galerkin P1 / P2 / Q1 / Q2 with strong Dirichlet data by elimination or the symmetric Nitsche condition (Nitsche
1971). The D4 checklist: hand values (load of a constant, the 5-point star of P1 on a Freudenthal mesh), exact
solves on fields in V_h (both boundary modes), the CSR values of ``sparse_direct``, the lineax tags, dtypes, jit,
vmap, check_grads, retracing and the ValueError rule.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.sparse as sps
from jax.test_util import check_grads

from cfdlab.fem.forms import DiffusionForm, LoadForm
from cfdlab.fem.poisson import PoissonProblem
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _space(cell, p, shape=(4, 4), dtype=jnp.float64, components=1):
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    mesh = make(shape, (0.0, 0.0), (1.0, 1.0))
    mesh = eqx.tree_at(lambda m: m.nodes, mesh, mesh.nodes.astype(dtype))
    return FunctionSpace(mesh, p, components=components)


def _exact(p):
    """Linear field (all spaces) or the quadratic patch field (P2, Q2 on affine cells); -Lap u = 0 or -2.8."""

    def u(x):
        lin = 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]
        quad = 0.8 * x[..., 0] ** 2 - 1.1 * x[..., 0] * x[..., 1] + 0.6 * x[..., 1] ** 2
        return lin + (quad if p == 2 else 0.0)

    f = -2.8 if p == 2 else 0.0
    return {"f": lambda x: f + 0.0 * x[..., 0], "g": u}


def _dense(problem, params):
    """Assembled full matrix (diffusion plus Nitsche) in float64 NumPy, forward only."""
    em = np.asarray(eqx.filter_jit(lambda pr: pr._element_matrices(params))(problem))
    cells = np.asarray(problem.space.cells)
    n = problem.space.dofmap.n_dofs
    rows = np.repeat(cells[:, :, None], cells.shape[1], axis=2).reshape(-1)
    cols = np.repeat(cells[:, None, :], cells.shape[1], axis=1).reshape(-1)
    return sps.coo_matrix((em.reshape(-1), (rows, cols)), shape=(n, n)).toarray()


def _forward_scale(a, b, u, free):
    """Section 2.2 forward-error scale ||A_FF^-1||_inf max_F (|A_FF||u_F| + |b_F|)."""
    aff = a[np.ix_(free, free)]
    terms = np.abs(aff) @ np.abs(u[free]) + np.abs(b)
    return float(np.max(np.sum(np.abs(np.linalg.inv(aff)), axis=1)) * np.max(terms))


def test_hand_value_load_of_constant():
    """Hand value: on the unit square split into two P1 triangles, u = 1 and f = 1 give r = K 1 - b = -b.

    K 1 = 0 (constants are in the kernel) and b_a = sum of |T| / 3 over the triangles at vertex a: 1/3 at the two
    diagonal vertices and 1/6 at the others; the entries sum to -|Omega| = -1.
    """
    prob = PoissonProblem(_space("triangle", 1, shape=(1, 1)))
    r = np.sort(np.asarray(prob.residual(jnp.ones(4), {"f": lambda x: 1.0 + 0.0 * x[..., 0]})))
    assert_array_roundoff(
        r, np.array([-1 / 3, -1 / 3, -1 / 6, -1 / 6]), n_ops=12, dtype="float64", label="poisson.hand.b"
    )


def test_hand_value_five_point_star():
    """Hand value: P1 on the 2 x 2 Freudenthal mesh is the 5-point star, K_cc = 4 and b_c = h^2 = 1/4.

    With f = 1 and g = 0 the single interior dof is u_c = b_c / K_cc = 1/16 (Courant 1943 equivalence).
    """
    prob = PoissonProblem(_space("triangle", 1, shape=(2, 2)))
    params = {"f": lambda x: 1.0 + 0.0 * x[..., 0], "g": lambda x: 0.0 * x[..., 0]}
    u = np.asarray(prob.solve(params, prob.sparse_direct(params)))
    centre = int(np.argmin(np.sum((np.asarray(prob.space.coordinates("dof")) - 0.5) ** 2, axis=1)))
    assert_roundoff(abs(u[centre] - 1 / 16), scale=1 / 16, n_ops=24, dtype="float64", label="poisson.hand.star")
    assert float(np.max(np.abs(np.delete(u, centre)))) == 0.0


@pytest.mark.parametrize(("cell", "p"), [("triangle", 1), ("triangle", 2), ("quadrilateral", 1), ("quadrilateral", 2)])
@pytest.mark.parametrize("boundary", ["dirichlet", "nitsche"])
def test_solve_reproduces_field_in_vh(cell, p, boundary):
    """Exactness on V_h (Galerkin orthogonality, Nitsche 1971 consistency): u in V_h gives u_h = I_h u.

    Forward error against ||A_FF^-1||_inf max_F (|A||u| + |b|), n_ops = 2 max_row_nnz; strong Dirichlet with
    SparseDirect and Nitsche (gamma = 10, all dofs free) with Phase 02 DenseLU.
    """
    space = _space(cell, p, shape=(3, 3))
    prob = PoissonProblem(space, boundary=boundary)
    params = _exact(p)
    lin = prob.sparse_direct(params) if boundary == "dirichlet" else DenseLU(throw=True)
    u = np.asarray(prob.solve(params, lin))
    exact = np.asarray(space.interpolate(params["g"]))
    a = _dense(prob, params)
    r0 = np.asarray(prob.residual(jnp.zeros(space.dofmap.n_dofs), params))
    free = np.asarray(prob._constraint.free())
    bnd = np.asarray(prob._constraint.dofs)
    b = -r0[free] - a[np.ix_(free, bnd)] @ exact[bnd]
    nnz = int(np.max(np.count_nonzero(a, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(u - exact))),
        scale=_forward_scale(a, b, exact, free),
        n_ops=2 * nnz,
        dtype="float64",
        label=f"poisson.solve.{cell}.P{p}.{boundary}",
    )


@pytest.mark.parametrize("boundary", ["dirichlet", "nitsche"])
def test_residual_is_diffusion_minus_load(boundary):
    """Dirichlet mode: r = K u - b (DiffusionForm, LoadForm); Nitsche mode adds the boundary term R_N(u)."""
    space = _space("triangle", 2, shape=(3, 2))
    params = {"f": lambda x: jnp.sin(x[..., 0]) + x[..., 1], "g": lambda x: x[..., 0] * x[..., 1]}
    prob = PoissonProblem(space, boundary=boundary)
    u = jax.random.normal(jax.random.key(0), (space.dofmap.n_dofs,))
    got = prob.residual(u, params)
    want = DiffusionForm(space).apply(u, params) - LoadForm(space)(params)
    if boundary == "dirichlet":
        assert_array_roundoff(got, want, n_ops=4 * 6, dtype="float64", label="poisson.residual.dirichlet")
    else:
        assert float(jnp.max(jnp.abs(got - want))) > 0.0
        a = _dense(prob, params)
        r0 = np.asarray(prob.residual(jnp.zeros_like(u), params))
        assert_array_roundoff(got, a @ np.asarray(u) + r0, n_ops=4 * 15, dtype="float64", label="poisson.affine")


@pytest.mark.parametrize("boundary", ["dirichlet", "nitsche"])
def test_operator_tags_and_sparse_direct_values(boundary):
    """The free-free operator is tagged symmetric PSD, is symmetric, and equals the CSR of sparse_direct."""
    space = _space("triangle", 2, shape=(3, 3))
    prob = PoissonProblem(space, boundary=boundary)
    params = _exact(2)
    op = prob.operator(params)
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    sd = prob.sparse_direct(params)
    assert sd.pattern.symmetric
    nf = int(sd.pattern.indptr.shape[0]) - 1
    assert nf == int(prob._constraint.free().shape[0])
    csr = sps.csr_matrix(
        (np.asarray(sd.values), np.asarray(sd.pattern.indices), np.asarray(sd.pattern.indptr)), (nf, nf)
    )
    dense = np.asarray(op.as_matrix())
    n_ops = 2 * space.cells.shape[1] * 6
    assert_array_roundoff(csr.toarray(), dense, n_ops=n_ops, dtype="float64", label=f"poisson.csr.{boundary}")
    assert_array_roundoff(dense, dense.T, n_ops=n_ops, dtype="float64", label=f"poisson.sym.{boundary}")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("boundary", ["dirichlet", "nitsche"])
def test_dtype_and_jit_equals_eager(dtype, boundary):
    """Dtype contract: float32 stays float32 (float64 too) in residual and solve; jit equals eager."""
    space = _space("triangle", 1, shape=(3, 3), dtype=dtype)
    prob = PoissonProblem(space, boundary=boundary)
    params = _exact(1)
    u = jax.random.normal(jax.random.key(3), (space.dofmap.n_dofs,), dtype=dtype)
    r = prob.residual(u, params)
    sol = prob.solve(params, DenseLU(throw=True))
    assert r.dtype == dtype
    assert sol.dtype == dtype
    assert u.dtype == dtype
    tag = np.dtype(dtype).name
    jr = eqx.filter_jit(lambda pr, v: pr.residual(v, params))(prob, u)
    assert_array_roundoff(jr, r, n_ops=4 * 6 * 6, dtype=tag, label=f"poisson.jit.{boundary}.{tag}")


def test_vmap_residual():
    """The residual batches over coefficient vectors: vmap equals the per-vector loop."""
    space = _space("triangle", 1, shape=(3, 3))
    prob = PoissonProblem(space, boundary="nitsche")
    params = _exact(1)
    batch = jax.random.normal(jax.random.key(1), (3, space.dofmap.n_dofs))
    out = jax.vmap(lambda v: prob.residual(v, params))(batch)
    assert out.shape == batch.shape
    for k in range(3):
        assert_array_roundoff(out[k], prob.residual(batch[k], params), n_ops=48, dtype="float64", label="poisson.vmap")


@pytest.mark.parametrize("boundary", ["dirichlet", "nitsche"])
def test_check_grads_residual(boundary):
    """The residual is linear in u and smooth in a load scale and the node coordinates: check_grads."""
    space = _space("triangle", 2, shape=(2, 2))
    nodes0 = space.mesh.nodes
    prob = PoissonProblem(space, boundary=boundary)

    def res(u, c, nodes):
        pr = eqx.tree_at(lambda q: q.space.mesh.nodes, prob, nodes)
        params = {
            "kappa": lambda x: 1.0 + 0.5 * x[..., 0] * x[..., 1],
            "f": lambda x: c * jnp.sin(x[..., 0] + 2.0 * x[..., 1]),
            "g": lambda x: c * x[..., 0] ** 2,
        }
        return pr.residual(u, params)

    u = jax.random.normal(jax.random.key(2), (space.dofmap.n_dofs,))
    check_grads(jax.jit(res), (u, jnp.asarray(0.8), nodes0), order=1, modes=("fwd", "rev"))


@pytest.mark.parametrize("boundary", ["dirichlet", "nitsche"])
def test_check_grads_solve(boundary):
    """Implicit differentiation of solve through SparseDirect (custom_linear_solve): check_grads in the data."""
    space = _space("triangle", 1, shape=(4, 4))
    prob = PoissonProblem(space, boundary=boundary)

    def objective(a):
        params = {
            "kappa": lambda x: 1.0 + 0.5 * a * x[..., 0] * x[..., 1],
            "f": lambda x: a * jnp.sin(jnp.pi * x[..., 0]) + 1.0,
            "g": lambda x: a * x[..., 1],
        }
        return jnp.sum(prob.solve(params, prob.sparse_direct(params)) ** 2)

    check_grads(jax.jit(objective), (jnp.asarray(0.7),), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted residual calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    space = _space("triangle", 1, shape=(3, 3))
    prob = PoissonProblem(space, boundary="nitsche")
    params = _exact(1)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(pr, v):
        return pr.residual(v, params)

    u = jnp.ones(space.dofmap.n_dofs)
    first = run(prob, u)
    second = run(prob, 2.0 * u)
    assert first.shape == second.shape == u.shape


def test_int_config_accepted():
    """An int gamma is accepted and stored as float (beartype hook rule, section 2.2); defaults per contract."""
    prob = PoissonProblem(_space("triangle", 1, shape=(2, 2)), boundary="nitsche", gamma=10)
    assert isinstance(prob.gamma, float)
    assert prob.gamma == 10.0
    default = PoissonProblem(_space("triangle", 1, shape=(2, 2)))
    assert default.boundary == "dirichlet"
    assert default.gamma == 10.0


@pytest.mark.parametrize(
    ("make", "match"),
    [(lambda: PoissonProblem(_space("triangle", 1, shape=(2, 2), components=2)), "components")],
    ids=["components-2"],
)
def test_invalid_config_raises(make, match):
    """Invalid config: a vector space (components != 1) raises ValueError (section 2.2 table)."""
    with pytest.raises(ValueError, match=match):
        make()


def _variable_kappa(p):
    """Coefficients kappa = 1 + 0.5 x y and f = -div(kappa grad u): linear (p = 1) or quadratic (p = 2) _exact field.

    By hand: div(kappa grad u) = kappa Lap u + 0.5 y u_x + 0.5 x u_y with Lap u = 2.8 (p = 2) or 0 (p = 1).
    """
    q = 1.0 if p == 2 else 0.0

    def f(x):
        xx, yy = x[..., 0], x[..., 1]
        ux = 1.7 + q * (1.6 * xx - 1.1 * yy)
        uy = -0.9 + q * (-1.1 * xx + 1.2 * yy)
        return -((1.0 + 0.5 * xx * yy) * 2.8 * q + 0.5 * yy * ux + 0.5 * xx * uy)

    return {"kappa": lambda x: 1.0 + 0.5 * x[..., 0] * x[..., 1], "f": f, "g": _exact(p)["g"]}


@pytest.mark.parametrize(("cell", "p"), [("triangle", 1), ("triangle", 2), ("quadrilateral", 1), ("quadrilateral", 2)])
def test_nitsche_variable_kappa_reproduces_field_in_vh(cell, p):
    """Amendment 8: Nitsche (Nitsche 1971) with variable kappa = 1 + 0.5 x y is consistent: u in V_h gives u_h = I_h u.

    The boundary terms evaluate params["kappa"] at the facet quadrature points; every integrand is polynomial
    within the rules' exactness, so the forward error is at round-off against ||A^-1||_inf max (|A||u| + |b|),
    n_ops = 2 max_row_nnz (gamma = 10, all dofs free, Phase 02 DenseLU).
    """
    space = _space(cell, p, shape=(3, 3))
    prob = PoissonProblem(space, boundary="nitsche")
    params = _variable_kappa(p)
    u = np.asarray(prob.solve(params, DenseLU(throw=True)))
    exact = np.asarray(space.interpolate(params["g"]))
    a = _dense(prob, params)
    b = -np.asarray(prob.residual(jnp.zeros(space.dofmap.n_dofs), params))
    nnz = int(np.max(np.count_nonzero(a, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(u - exact))),
        scale=_forward_scale(a, b, exact, np.arange(space.dofmap.n_dofs)),
        n_ops=2 * nnz,
        dtype="float64",
        label=f"poisson.nitsche.kappa.{cell}.P{p}",
    )

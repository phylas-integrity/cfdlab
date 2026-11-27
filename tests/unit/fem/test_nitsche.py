"""Unit tests for cfdlab.fem.nitsche: the symmetric Nitsche weak Dirichlet condition (contract sections 3.7 and 9).

Nitsche 1971: R_a(u) = sum_e int_e [-kappa (dn u) phi_a - kappa (dn phi_a)(u - g) + gamma kappa p^2 / h_e (u - g)
phi_a]. The D4 checklist: hand values on one-square meshes, consistency (Galerkin orthogonality) on fields in V_h,
the affine split into ``bilinear`` and the data term, symmetry and coercivity, an exact solve, dtypes, jit, vmap,
check_grads, retracing and the ValueError rules.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.field import make_field
from cfdlab.fem.forms import DiffusionForm, LoadForm
from cfdlab.fem.nitsche import NitscheDirichlet
from cfdlab.fem.space import FunctionSpace
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

ELEMENTS = [
    pytest.param("triangle", 1, id="P1"),
    pytest.param("triangle", 2, id="P2"),
    pytest.param("quadrilateral", 1, id="Q1"),
    pytest.param("quadrilateral", 2, id="Q2"),
]


def _space(cell, p, shape=(6, 5), upper=(2.0, 1.5), dtype=jnp.float64, components=1):
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    mesh = make(shape, (0.0, 0.0), upper)
    mesh = eqx.tree_at(lambda m: m.nodes, mesh, mesh.nodes.astype(dtype))
    return FunctionSpace(mesh, p, components=components)


def _field(space, u):
    return make_field(u.reshape(-1, 1), space, "dof", ("u",))


def _exact(p):
    """Patch fields: linear (degree 1) and quadratic (degree 2); returns (u, Lap u)."""

    def u(x):
        lin = 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]
        return lin + (0.8 * x[..., 0] ** 2 - 1.1 * x[..., 0] * x[..., 1] + 0.6 * x[..., 1] ** 2 if p == 2 else 0.0)

    return u, (2.8 if p == 2 else 0.0)


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_hand_value_penalty_sum(cell, p):
    """Partition of unity: with u = 0, g = 1, sum_a R_a = -gamma kappa p^2 sum_e |e| / h_e = -gamma kappa p^2 n_bf.

    sum_a phi_a = 1 and sum_a dn phi_a = 0, so only the penalty term survives; the 2 x 2 unit-square mesh has
    n_bf = 8 boundary facets. kappa = 2, gamma = 10.
    """
    space = _space(cell, p, shape=(2, 2), upper=(1.0, 1.0))
    bc = NitscheDirichlet(value=lambda x, t, prm: jnp.ones(x.shape[:-1]), gamma=10.0, kappa=2.0)
    r = bc.residual(_field(space, jnp.zeros(space.dofmap.n_dofs)), 0.0, None)
    assert r.shape == (space.dofmap.n_dofs,)
    want = -10.0 * 2.0 * p**2 * 8
    assert_roundoff(
        float(jnp.sum(r) - want),
        scale=float(jnp.sum(jnp.abs(r))),
        n_ops=space.dofmap.n_dofs + 8 * (p + 2),
        dtype="float64",
        label=f"nitsche.hand.sum.{cell}{p}",
    )


@pytest.mark.parametrize(("cell", "want"), [("triangle", -24.0), ("quadrilateral", -20.0)])
def test_hand_value_corner(cell, want):
    """Corner dof (0, 0) of the one-square mesh, P1 / Q1, u = 0, g = 1, kappa = 2, gamma = 10.

    R_A = kappa sum_e int_e dn phi_A - gamma kappa / h_e sum_e int_e phi_A. The penalty term: phi_A integrates to
    1/2 on the bottom and left edges, so -gamma kappa = -20. Flux term, triangles (cells (0,0),(1,0),(1,1) and
    (0,0),(1,1),(0,1)): dn phi_A = 0 on the bottom and left edges, -1 on the right (phi_A = 1 - x) and top
    (phi_A = 1 - y) edges, so kappa (-2) = -4 and R_A = -24. Quadrilateral, phi_A = (1 - x)(1 - y): dn phi_A
    integrates to 1/2, 1/2 (bottom, left) and -1/2, -1/2 (top, right), so the flux term is 0 and R_A = -20.
    """
    space = _space(cell, 1, shape=(1, 1), upper=(1.0, 1.0))
    bc = NitscheDirichlet(value=lambda x, t, prm: jnp.ones(x.shape[:-1]), gamma=10.0, kappa=2.0)
    r = bc.residual(_field(space, jnp.zeros(space.dofmap.n_dofs)), 0.0, None)
    assert_roundoff(float(r[0] - want), scale=22.0, n_ops=12, dtype="float64", label=f"nitsche.hand.corner.{cell}")


def _matrices(space, bc, kappa):
    k = np.asarray(DiffusionForm(space).to_bcoo({"kappa": lambda x: kappa + 0 * x[..., 0]}).todense())
    n = np.asarray(bc.bilinear(space).to_bcoo(None).todense())
    return k, n


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_consistency(cell, p):
    """Galerkin orthogonality of symmetric Nitsche: the full residual of the interpolant of u in V_h vanishes.

    -div(kappa grad u) = f with kappa = 1.3, u linear (p = 1) or quadratic (p = 2, rectangles, so Q2 reproduces
    it), f = -kappa Lap u, g = u. Every row: assert_roundoff(max_i |R_i|, scale = max_i (|K + N||u| + |b|)_i,
    n_ops = 2 max_row_nnz) with b the load plus the Nitsche data term (section 8, P07-C03 scale rule).
    """
    kappa = 1.3
    space = _space(cell, p, shape=(4, 3))
    u_fn, lap = _exact(p)
    bc = NitscheDirichlet(value=lambda x, t, prm: u_fn(x), gamma=10.0, kappa=kappa)
    u = space.interpolate(u_fn)
    params = {"kappa": lambda x: kappa + 0 * x[..., 0], "f": lambda x: -kappa * lap + 0 * x[..., 0]}

    @eqx.filter_jit
    def parts(sp, v):
        load = LoadForm(sp)(params)
        data = -bc.residual(_field(sp, jnp.zeros_like(v)), 0.0, None)
        return load, data, DiffusionForm(sp).apply(v, params) - load + bc.residual(_field(sp, v), 0.0, None)

    load, data, r = parts(space, u)
    k, n = _matrices(space, bc, kappa)
    terms = np.abs(k + n) @ np.abs(np.asarray(u)) + np.abs(np.asarray(load)) + np.abs(np.asarray(data))
    nnz = int(np.max(np.count_nonzero(k + n, axis=1)))
    assert_roundoff(
        float(jnp.max(jnp.abs(r))),
        scale=float(np.max(terms)),
        n_ops=2 * nnz,
        dtype="float64",
        label=f"nitsche.consistency.{cell}{p}",
    )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_affine_split_and_symmetry(cell, p):
    """R(u) = N u + R(0) with N = bilinear(space) symmetric (the symmetric variant of Nitsche 1971)."""
    space = _space(cell, p, shape=(3, 2))
    bc = NitscheDirichlet(value=lambda x, t, prm: jnp.sin(x[..., 0]) * x[..., 1], gamma=7.0, kappa=0.9)
    u = jax.random.normal(jax.random.key(0), (space.dofmap.n_dofs,))
    form = bc.bilinear(space)
    zero = bc.residual(_field(space, jnp.zeros_like(u)), 0.0, None)
    got = bc.residual(_field(space, u), 0.0, None)
    assert_array_roundoff(
        got,
        form.apply(u, None) + zero,
        n_ops=8 * space.cells.shape[1],
        dtype="float64",
        label=f"nitsche.split.{cell}{p}",
    )
    n = np.asarray(form.to_bcoo(None).todense())
    assert_roundoff(
        float(np.max(np.abs(n - n.T))),
        scale=float(np.max(np.abs(n))),
        n_ops=4 * space.cells.shape[1] * (p + 2),
        dtype="float64",
        label=f"nitsche.symmetric.{cell}{p}",
    )
    free = jnp.arange(space.dofmap.n_dofs)
    assert form.pattern(free, free).symmetric


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_coercive_at_gamma_10(cell, p):
    """K + N is symmetric positive definite for gamma = 10 (no Dirichlet elimination: Nitsche alone fixes u).

    float64 numpy.linalg.eigvalsh (forward only): assert_positive([lam_min], scale = lam_max).
    """
    space = _space(cell, p, shape=(3, 3), upper=(1.0, 1.0))
    bc = NitscheDirichlet(value=lambda x, t, prm: 0.0 * x[..., 0], gamma=10.0)
    k, n = _matrices(space, bc, 1.0)
    lam = np.linalg.eigvalsh(k + n)
    assert_positive([lam[0]], scale=float(lam[-1]), label=f"nitsche.coercive.{cell}{p}")


@pytest.mark.parametrize(("cell", "p"), [("triangle", 1), ("quadrilateral", 1)])
def test_solve_reproduces_linear_field(cell, p):
    """Laplace with Nitsche data of a linear field is solved exactly: (K + N) u = -R(0) gives u_h = u.

    Forward error against ||(K + N)^-1||_inf max_i (|K + N||u| + |b|)_i, n_ops = 2 max_row_nnz (section 2.2).
    """
    space = _space(cell, p)
    u_fn, _ = _exact(1)
    bc = NitscheDirichlet(value=lambda x, t, prm: u_fn(x), gamma=10.0)
    k, n = _matrices(space, bc, 1.0)
    b = -np.asarray(bc.residual(_field(space, jnp.zeros(space.dofmap.n_dofs)), 0.0, None))
    u = np.linalg.solve(k + n, b)
    exact = np.asarray(space.interpolate(u_fn))
    scale = float(
        np.max(np.sum(np.abs(np.linalg.inv(k + n)), axis=1)) * np.max(np.abs(k + n) @ np.abs(exact) + np.abs(b))
    )
    nnz = int(np.max(np.count_nonzero(k + n, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(u - exact))), scale=scale, n_ops=2 * nnz, dtype="float64", label=f"nitsche.solve.{cell}{p}"
    )


def test_weak_family():
    """Weak family: kind is "weak" and pad raises NotImplementedError by design (AbstractBoundaryCondition contract)."""
    space = _space("triangle", 1, shape=(2, 2))
    bc = NitscheDirichlet(value=lambda x, t, prm: 0.0 * x[..., 0], gamma=10.0)
    assert bc.kind == "weak"
    with pytest.raises(NotImplementedError, match="residual"):
        bc.pad(_field(space, jnp.zeros(space.dofmap.n_dofs)), 0.0, None)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too); jit equals eager; t and params reach the datum."""
    space = _space("triangle", 2, shape=(3, 2), dtype=dtype)
    bc = NitscheDirichlet(value=lambda x, t, prm: prm["a"] * x[..., 0] + t, gamma=10.0)
    u = jnp.linspace(0.0, 1.0, space.dofmap.n_dofs, dtype=dtype)
    params = {"a": jnp.asarray(0.5, dtype=dtype)}
    r = bc.residual(_field(space, u), 0.25, params)
    assert r.dtype == dtype

    @eqx.filter_jit
    def run(sp, v, t, prm):
        return bc.residual(_field(sp, v), t, prm)

    tag = np.dtype(dtype).name
    assert_array_roundoff(run(space, u, 0.25, params), r, n_ops=48, dtype=tag, label=f"nitsche.jit.{tag}")
    shifted = bc.residual(_field(space, u), 1.25, params)
    assert float(jnp.max(jnp.abs(shifted - r))) > 0.0


def test_vmap_residual():
    """The residual batches over field data: vmap equals the per-vector loop."""
    space = _space("quadrilateral", 1, shape=(3, 3))
    bc = NitscheDirichlet(value=lambda x, t, prm: x[..., 1], gamma=10.0)
    batch = jax.random.normal(jax.random.key(1), (3, space.dofmap.n_dofs))
    out = jax.vmap(lambda v: bc.residual(_field(space, v), 0.0, None))(batch)
    for k in range(3):
        want = bc.residual(_field(space, batch[k]), 0.0, None)
        assert_array_roundoff(out[k], want, n_ops=24, dtype="float64", label="nitsche.vmap")


@pytest.mark.parametrize(("cell", "p"), [("triangle", 2), ("quadrilateral", 1)])
def test_check_grads(cell, p):
    """The residual is affine in u and smooth in the datum amplitude and the node coordinates: check_grads."""
    space = _space(cell, p, shape=(2, 2))
    bc = NitscheDirichlet(value=lambda x, t, prm: prm["a"] * jnp.cos(x[..., 0]), gamma=10.0, kappa=1.5)

    def res(u, a, nodes):
        sp = eqx.tree_at(lambda s: s.mesh.nodes, space, nodes)
        return bc.residual(_field(sp, u), 0.0, {"a": a})

    u = jax.random.normal(jax.random.key(2), (space.dofmap.n_dofs,))
    check_grads(jax.jit(res), (u, jnp.asarray(0.6), space.mesh.nodes), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted residual calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    space = _space("triangle", 1, shape=(2, 2))
    bc = NitscheDirichlet(value=lambda x, t, prm: 0.0 * x[..., 0], gamma=10.0)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v):
        return bc.residual(_field(space, v), 0.0, None)

    u = jnp.ones(space.dofmap.n_dofs)
    assert bool(jnp.array_equal(run(2.0 * u), 2.0 * run(u)))


def test_int_config_accepted():
    """Integer gamma and kappa are accepted and stored as floats (beartype hook rule, section 2.2)."""
    bc = NitscheDirichlet(value=lambda x, t, prm: 0.0 * x[..., 0], gamma=10, kappa=1)
    assert isinstance(bc.gamma, float)
    assert isinstance(bc.kappa, float)
    assert (bc.gamma, bc.kappa) == (10.0, 1.0)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: NitscheDirichlet(value=lambda x, t, prm: x[..., 0], gamma=0.0), "gamma"),
        (lambda: NitscheDirichlet(value=lambda x, t, prm: x[..., 0], gamma=-1.0), "gamma"),
        (lambda: NitscheDirichlet(value=lambda x, t, prm: x[..., 0], gamma=1.0, kappa=0.0), "kappa"),
        (
            lambda: NitscheDirichlet(value=lambda x, t, prm: x[..., 0], gamma=1.0).bilinear(
                _space("triangle", 1, shape=(2, 2), components=2)
            ),
            "components",
        ),
    ],
    ids=["gamma-zero", "gamma-negative", "kappa-zero", "vector-space"],
)
def test_invalid_config_raises(make, match):
    """Invalid config: gamma <= 0 (section 2.2 table), kappa <= 0 and vector spaces raise ValueError."""
    with pytest.raises(ValueError, match=match):
        make()

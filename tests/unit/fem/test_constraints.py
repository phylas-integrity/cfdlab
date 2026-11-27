"""Unit tests for cfdlab.fem.constraints: Dirichlet elimination and wall dof sets (contract sections 2.2 and 3.6)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.constraints import DirichletConstraint, free_slip_dofs, no_slip_dofs
from cfdlab.fem.forms import DiffusionForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.sparse_direct import SparseDirect
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

_A = np.array([[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]])
LOWER, UPPER = (0.0, 0.0), (2.0, 1.5)


def _op(dtype=jnp.float64):
    a = jnp.asarray(_A, dtype=dtype)
    return lambda u: a @ u


def _space(cell, p, components=1, shape=(6, 5)):
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    return FunctionSpace(make(shape, LOWER, UPPER), p, components=components)


def test_hand_values():
    """Elimination of dof 2 of A = tridiag(-1, 2, -1) with g = 5.

    By hand: A_FF = [[2, -1], [-1, 2]] and b_F - A_FC g = (b_0, b_1 + 5); extend inserts g; the reaction is
    (A u - b)_2.
    """
    con = DirichletConstraint(jnp.asarray([2]), 3)
    assert np.array_equal(np.asarray(con.free()), [0, 1])
    g = jnp.asarray([5.0])
    op_ff, rhs = con.restrict(_op(), g)
    assert isinstance(op_ff, lx.FunctionLinearOperator)
    assert np.array_equal(np.asarray(op_ff.as_matrix()), [[2.0, -1.0], [-1.0, 2.0]])
    assert np.array_equal(np.asarray(rhs(jnp.asarray([1.0, 2.0, 3.0]))), [1.0, 7.0])
    u = con.extend(jnp.asarray([3.0, 4.0]), g)
    assert np.array_equal(np.asarray(u), [3.0, 4.0, 5.0])
    react = con.reaction(_op(), u, jnp.asarray([1.0, 1.0, 1.0]))
    assert react.shape == (1,)
    assert np.array_equal(np.asarray(react), [2.0 * 5.0 - 4.0 - 1.0])


@pytest.mark.parametrize(("cell", "p"), [("triangle", 1), ("triangle", 2), ("quadrilateral", 1), ("quadrilateral", 2)])
def test_constrained_solve_reproduces_linear_field(cell, p):
    """Galerkin exactness on V_h: Laplace with Dirichlet data of u = 0.3 + 1.7 x - 0.9 y is solved exactly.

    The restricted system A_FF u_F = -A_FC g is solved by SparseDirect on form.pattern(free, free); the forward
    error scale is ||A_FF^-1||_inf max_F (|A||u| + |b|) (section 2.2) with n_ops = 2 max_row_nnz. The reaction
    (A u - b)_C sums to zero (1^T K u = 0 since K 1 = 0: zero net boundary flux of a harmonic field).
    """
    space = _space(cell, p)
    form = DiffusionForm(space)
    x = np.asarray(space.coordinates("dof"))
    exact = 0.3 + 1.7 * x[:, 0] - 0.9 * x[:, 1]
    con = DirichletConstraint(space.dofmap.boundary_dofs, space.dofmap.n_dofs)
    free = con.free()
    g = jnp.asarray(exact[np.asarray(con.dofs)])

    def op(u):
        return form.apply(u, None)

    op_ff, rhs = con.restrict(op, g)
    b = jnp.zeros(space.dofmap.n_dofs)
    pat = form.pattern(free, free)
    sol = SparseDirect(pat, pat.values(form.element_matrices(None))).solve(op_ff, rhs(b))
    u = con.extend(sol.value, g)
    k = np.asarray(form.to_bcoo(None).todense())
    kff = k[np.ix_(np.asarray(free), np.asarray(free))]
    row_nnz = int(np.max(np.count_nonzero(k, axis=1)))
    terms = (np.abs(k) @ np.abs(exact))[np.asarray(free)]
    scale = float(np.max(np.sum(np.abs(np.linalg.inv(kff)), axis=1)) * np.max(terms))
    label = f"constraints.solve.{cell}{p}"
    assert_roundoff(
        float(np.max(np.abs(np.asarray(u) - exact))), scale=scale, n_ops=2 * row_nnz, dtype="float64", label=label
    )
    react = np.asarray(con.reaction(op, u, b))
    assert_roundoff(
        float(abs(react.sum())),
        scale=float(np.sum(np.abs(k) @ np.abs(np.asarray(u)))),
        n_ops=space.dofmap.n_dofs * row_nnz,
        dtype="float64",
        label=f"constraints.reaction.{cell}{p}",
    )


@pytest.mark.parametrize(
    ("cell", "p", "n_free_slip", "n_no_slip"),
    [
        ("triangle", 1, 26, 44),
        ("triangle", 2, 48, 88),
        ("quadrilateral", 1, 26, 44),
        ("quadrilateral", 2, 48, 88),
    ],
)
def test_wall_dofs(cell, p, n_free_slip, n_no_slip):
    """Free slip constrains the normal component (u_x on x walls, u_y on y walls, corners both); no slip both.

    Counts on the 6 x 5 box: x walls hold 5 p + 1 dofs each, y walls 6 p + 1, so free slip has
    2 (5 p + 1) + 2 (6 p + 1) entries and no slip 2 (2 (6 p + 5 p)) (every boundary dof, two components).
    """
    space = _space(cell, p, components=2)
    fs = np.asarray(free_slip_dofs(space, LOWER, UPPER))
    ns = np.asarray(no_slip_dofs(space))
    assert fs.size == n_free_slip
    assert ns.size == n_no_slip
    assert np.array_equal(fs, np.unique(fs))
    assert np.array_equal(ns, np.unique(ns))
    assert np.all(np.isin(fs, ns))
    x = np.asarray(space.dofmap.dof_coordinates)
    on_x = np.isin(x[:, 0], LOWER[:1] + UPPER[:1])
    on_y = np.isin(x[:, 1], LOWER[1:] + UPPER[1:])
    want = np.sort(np.concatenate([2 * np.flatnonzero(on_x), 2 * np.flatnonzero(on_y) + 1]))
    assert np.array_equal(fs, want)
    bnd = np.asarray(space.dofmap.boundary_dofs)
    assert np.array_equal(ns, np.sort(np.concatenate([2 * bnd, 2 * bnd + 1])))


def test_free_and_dofs_partition():
    """The free set is the sorted complement of the constrained dofs: free and dofs partition range(n)."""
    con = DirichletConstraint(jnp.asarray([7, 0, 3]), 9)
    free = np.asarray(con.free())
    assert np.array_equal(free, [1, 2, 4, 5, 6, 8])
    assert np.array_equal(np.sort(np.concatenate([free, np.asarray(con.dofs)])), np.arange(9))
    u = con.extend(jnp.arange(6.0), jnp.asarray([-1.0, -2.0, -3.0]))
    assert np.array_equal(np.asarray(u), [-2.0, 0.0, 1.0, -3.0, 2.0, 3.0, 4.0, -1.0, 5.0])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too) in the restricted operator, load map, extend and reaction."""
    con = DirichletConstraint(jnp.asarray([0]), 3)
    g = jnp.asarray([1.5], dtype=dtype)
    b = jnp.asarray([0.25, 0.5, 0.75], dtype=dtype)
    op_ff, rhs = con.restrict(_op(dtype), g)
    v = jnp.asarray([0.3, -0.7], dtype=dtype)
    outs = (op_ff.mv(v), rhs(b), con.extend(v, g), con.reaction(_op(dtype), con.extend(v, g), b))
    for out in outs:
        assert out.dtype == dtype

    @eqx.filter_jit
    def run(c, v, g, b):
        o, r = c.restrict(_op(dtype), g)
        return o.mv(v), r(b), c.extend(v, g), c.reaction(_op(dtype), c.extend(v, g), b)

    tag = np.dtype(dtype).name
    for i, (j, e) in enumerate(zip(run(con, v, g, b), outs, strict=True)):
        assert_array_roundoff(j, e, n_ops=6, dtype=tag, label=f"constraints.jit.{tag}.{i}")


def test_vmap_extend_and_restrict():
    """Extend and the restricted operator batch over vectors: vmap equals the per-vector loop."""
    con = DirichletConstraint(jnp.asarray([1]), 3)
    g = jnp.asarray([2.0])
    op_ff, rhs = con.restrict(_op(), g)
    batch = jax.random.normal(jax.random.key(0), (4, 2))
    ext = jax.vmap(lambda v: con.extend(v, g))(batch)
    mv = jax.vmap(op_ff.mv)(batch)
    for k in range(4):
        assert bool(jnp.array_equal(ext[k], con.extend(batch[k], g)))
        assert_array_roundoff(mv[k], op_ff.mv(batch[k]), n_ops=6, dtype="float64", label="constraints.vmap")
    assert rhs(jnp.ones(3)).shape == (2,)


def test_check_grads():
    """The elimination maps are linear in (v, g, b, u): check_grads order 1, fwd and rev."""
    con = DirichletConstraint(jnp.asarray([2]), 3)

    def maps(v, g, b):
        op_ff, rhs = con.restrict(_op(), g)
        u = con.extend(v, g)
        return jnp.concatenate([op_ff.mv(v), rhs(b), u, con.reaction(_op(), u, b)])

    args = (jnp.asarray([0.3, -0.2]), jnp.asarray([1.1]), jnp.asarray([0.5, -0.4, 0.9]))
    check_grads(jax.jit(maps), args, order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted extend calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    con = DirichletConstraint(jnp.asarray([0, 2]), 4)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(c, v, g):
        return c.extend(v, g)

    first = run(con, jnp.asarray([1.0, 2.0]), jnp.asarray([3.0, 4.0]))
    second = run(con, jnp.asarray([2.0, 4.0]), jnp.asarray([6.0, 8.0]))
    assert bool(jnp.array_equal(second, 2.0 * first))


def test_int_config_accepted():
    """Integer configuration is accepted: int n, int dofs and int wall bounds (stored as floats in the comparison)."""
    con = DirichletConstraint(jnp.asarray([1], dtype=jnp.int32), 3)
    assert isinstance(con.n, int)
    assert con.n == 3
    assert con.dofs.dtype == jnp.int32
    space = _space("triangle", 1, components=2, shape=(2, 2))
    a = np.asarray(free_slip_dofs(space, (0, 0), (2.0, 1.5)))
    b = np.asarray(
        free_slip_dofs(FunctionSpace(structured_simplex_mesh((2, 2), (0, 0), (1, 1)), 1, components=2), (0, 0), (1, 1))
    )
    assert a.size == b.size == 12


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: DirichletConstraint(jnp.asarray([3]), 3), "out of range"),
        (lambda: DirichletConstraint(jnp.asarray([-1]), 3), "out of range"),
        (lambda: DirichletConstraint(jnp.asarray([1, 1]), 3), "duplicate"),
        (lambda: DirichletConstraint(jnp.asarray([1]), 3).extend(jnp.zeros(2), jnp.zeros(2)), "values"),
        (lambda: DirichletConstraint(jnp.asarray([1]), 3).restrict(_op(), jnp.zeros(2)), "values"),
        (lambda: free_slip_dofs(_space("triangle", 1, shape=(2, 2)), LOWER, UPPER), "components"),
    ],
    ids=["above", "negative", "duplicate", "extend-values", "restrict-values", "free-slip-scalar"],
)
def test_invalid_config_raises(make, match):
    """Dof out of range, duplicate dofs and values of the wrong shape raise ValueError (section 2.2 table)."""
    with pytest.raises(ValueError, match=match):
        make()

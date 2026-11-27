"""Unit tests for cfdlab.linalg.sparse_direct (static CSR pattern and the SparseDirect solver, implicit AD)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.sparse
from jax.test_util import check_grads

from cfdlab.bc.weak import boundary_node_indices
from cfdlab.core.interfaces import AbstractLinearSolver, LinearSolution
from cfdlab.linalg.sparse_direct import SparseDirect, SparsePattern
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
)

pytestmark = pytest.mark.unit

N_MESH = 16
THETA0 = (1.0, 0.5, 0.0)  # (a, c, s): load amplitude, conductivity slope, node shift
DTHETA = (0.7, -0.4, 0.05)
SKEW = 0.05  # skew perturbation 0.05 beta sign(col - row), beta = 1
H0 = 1e-2
_DLAM = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # reference gradients of the P1 barycentrics

_MESH = structured_simplex_mesh((N_MESH, N_MESH), (0.0, 0.0), (1.0, 1.0))
_NODES = np.asarray(_MESH.nodes)
_CELLS = np.asarray(_MESH.cells)
_N = _NODES.shape[0]
_FREE = np.setdiff1d(np.arange(_N), np.asarray(boundary_node_indices(_MESH)))
_NF = _FREE.size
_ROWS = np.broadcast_to(_CELLS[:, :, None], (_CELLS.shape[0], 3, 3))
_COLS = np.broadcast_to(_CELLS[:, None, :], (_CELLS.shape[0], 3, 3))


def _pattern(symmetric, free=_FREE, rows=_ROWS, cols=_COLS, shape=(_N, _N), **kw):
    return SparsePattern(jnp.asarray(rows), jnp.asarray(cols), jnp.asarray(free), shape, symmetric=symmetric, **kw)


def _p1(theta, skew, dtype=jnp.float64):
    """Test-local P1 assembly (one-point rule): element matrices, load and node coordinates for theta = (a, c, s).

    Conductivity kappa = 1 + c x y, load f = a sin(pi x) sin(2 pi y) + 1, node shift x += s sin(pi x) sin(pi y);
    the optional skew part adds 0.05 sign(col - row) per element entry (a nonsymmetric, still nonsingular A).
    """
    a, c, s = theta[0], theta[1], theta[2]
    nodes = jnp.asarray(_NODES, dtype=dtype)
    nodes = nodes.at[:, 0].add(s * jnp.sin(jnp.pi * nodes[:, 0]) * jnp.sin(jnp.pi * nodes[:, 1]))
    x = nodes[_CELLS]
    jac = jnp.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]], axis=-1)
    det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
    inv = (
        jnp.stack([jnp.stack([jac[:, 1, 1], -jac[:, 0, 1]], -1), jnp.stack([-jac[:, 1, 0], jac[:, 0, 0]], -1)], -2)
        / det[:, None, None]
    )
    g = jnp.asarray(_DLAM, dtype=dtype) @ inv
    xc = jnp.mean(x, axis=1)
    kappa = 1.0 + c * xc[:, 0] * xc[:, 1]
    em = (0.5 * det * kappa)[:, None, None] * (g @ jnp.swapaxes(g, 1, 2))
    if skew:
        em = em + SKEW * jnp.sign(jnp.asarray(_COLS - _ROWS, dtype=dtype))
    f = a * jnp.sin(jnp.pi * xc[:, 0]) * jnp.sin(2.0 * jnp.pi * xc[:, 1]) + 1.0
    load = jnp.zeros(_N, dtype=dtype).at[_CELLS].add(jnp.broadcast_to((0.5 * det * f / 3.0)[:, None], (det.size, 3)))
    return em, load[_FREE]


def _operator(em):
    """Matrix-free free-free operator: scatter the free vector, gather-multiply-scatter-add, restrict."""

    def mv(v):
        u = jnp.zeros(_N, dtype=v.dtype).at[_FREE].set(v, unique_indices=True)
        y = jnp.zeros(_N, dtype=v.dtype).at[_CELLS].add(jnp.einsum("cab,cb->ca", em, u[_CELLS]))
        return y[_FREE]

    return lx.FunctionLinearOperator(mv, jax.ShapeDtypeStruct((_NF,), em.dtype))


def _dense(em):
    """Return the assembled free-free block in NumPy (float64)."""
    full = np.zeros((_N, _N))
    np.add.at(full, (_ROWS, _COLS), np.asarray(em, dtype=np.float64))
    return full[np.ix_(_FREE, _FREE)]


def _solve(theta, skew):
    pattern = _pattern(not skew)
    em, b = _p1(theta, skew)
    return SparseDirect(pattern, pattern.values(em)).solve(_operator(em), b), em, b


def _objective(skew):
    pattern = _pattern(not skew)

    def J(theta):
        em, b = _p1(theta, skew)
        u = SparseDirect(pattern, pattern.values(em)).solve(_operator(em), b).value
        return jnp.sum(u**3) / _NF if skew else jnp.sum(u**2) / _NF

    return jax.jit(J)


def _hand():
    """Two 2 x 2 element matrices [[2, -1], [-1, 2]] on dofs (0, 1) and (1, 2): A = [[2,-1,0],[-1,4,-1],[0,-1,2]]."""
    rows = jnp.asarray([[[0, 0], [1, 1]], [[1, 1], [2, 2]]])
    cols = jnp.asarray([[[0, 1], [0, 1]], [[1, 2], [1, 2]]])
    em = jnp.asarray([[[2.0, -1.0], [-1.0, 2.0]]] * 2)
    return rows, cols, em


def _hand_op(em, dtype=jnp.float64):
    a = jnp.zeros((3, 3), dtype=dtype).at[jnp.asarray([[0, 0], [1, 1]]), jnp.asarray([[0, 1], [0, 1]])].add(em[0])
    a = a.at[jnp.asarray([[1, 1], [2, 2]]), jnp.asarray([[1, 2], [1, 2]])].add(em[1])
    return lx.MatrixLinearOperator(a), a


def test_hand_value_and_fields():
    """CSR of A = [[2,-1,0],[-1,4,-1],[0,-1,2]] from two element matrices (duplicates summed).

    A x = [0, 4, 4] has x = [1, 2, 3].
    """
    rows, cols, em = _hand()
    p = SparsePattern(rows, cols, jnp.arange(3), (3, 3), symmetric=True)
    assert p.nnz == 7
    assert p.symmetric is True
    assert np.array_equal(np.asarray(p.indptr), [0, 2, 5, 7])
    assert np.array_equal(np.asarray(p.indices), [0, 1, 0, 1, 2, 1, 2])
    assert np.array_equal(np.asarray(p.values(em)), [2.0, -1.0, -1.0, 4.0, -1.0, -1.0, 2.0])
    op, _ = _hand_op(em)
    sol = SparseDirect(p, p.values(em)).solve(op, jnp.asarray([0.0, 4.0, 4.0]))
    assert isinstance(sol, LinearSolution)
    assert_array_roundoff(sol.value, np.array([1.0, 2.0, 3.0]), n_ops=9, dtype="float64", label="sparse_direct.hand")
    assert int(sol.num_steps) == 0
    assert bool(sol.converged)
    assert sol.num_steps.shape == ()
    assert sol.residual_norm.shape == ()
    assert sol.converged.shape == ()


def test_pattern_restricts_to_free_block():
    """Eliminating dof 1 keeps only the free-free entries: the block of A on {0, 2} is diag(2, 2), nnz 2."""
    rows, cols, em = _hand()
    p = SparsePattern(rows, cols, jnp.asarray([0, 2]), (3, 3))
    assert p.nnz == 2
    assert np.array_equal(np.asarray(p.indptr), [0, 1, 2])
    assert np.array_equal(np.asarray(p.indices), [0, 1])
    assert np.array_equal(np.asarray(p.values(em)), [2.0, 2.0])
    assert p.symmetric is False


@pytest.mark.parametrize("skew", [False, True])
def test_values_and_transpose_match_scipy(skew):
    """Pattern CSR equals SciPy's CSR of the summed free-free block, and the transposed CSR equals that of A^T.

    The values are segment sums of at most 6 element entries per slot (the vertex valence of the Freudenthal mesh),
    so they agree with the NumPy sum to round-off with n_ops = 6.
    """
    p = _pattern(not skew)
    em, _ = _p1(THETA0, skew)
    a = _dense(em)
    loc = np.full(_N, -1)
    loc[_FREE] = np.arange(_NF)
    r, c, e = loc[_ROWS].ravel(), loc[_COLS].ravel(), np.asarray(em).ravel()
    m = (r >= 0) & (c >= 0)
    ref = scipy.sparse.coo_matrix((e[m], (r[m], c[m])), shape=a.shape).tocsr()  # keeps structural zeros
    ref.sort_indices()
    v = np.asarray(p.values(em))
    mine = scipy.sparse.csr_matrix((v, np.asarray(p.indices), np.asarray(p.indptr)), shape=a.shape)
    assert p.nnz == ref.nnz
    assert np.array_equal(np.asarray(p.indptr), ref.indptr)
    assert np.array_equal(np.asarray(p.indices), ref.indices)
    assert_array_roundoff(v, ref.data, n_ops=6, dtype="float64", label=f"sparse_direct.values:skew={skew}")
    vt = v[np.asarray(p.transpose_perm)]
    trans = scipy.sparse.csr_matrix(
        (vt, np.asarray(p.transpose_indices), np.asarray(p.transpose_indptr)), shape=a.shape
    )
    assert np.array_equal(trans.toarray(), mine.toarray().T)


def test_matches_dense():
    """Forward error of the spsolve path against a dense LU solve on the P1 16 x 16 Poisson free block.

    Both solves are backward stable (Higham 2002, Thm 9.4, doi:10.1137/1.9780898718027), so they differ by at most
    the forward-error scale ||A^-1||_inf max_i (|A||x| + |b|)_i times gamma_{3 n_free}.
    """
    sol, em, b = _solve(THETA0, False)
    a = _dense(em)
    x_dense = np.linalg.solve(a, np.asarray(b))
    x = np.asarray(sol.value)
    scale = np.max(np.sum(np.abs(np.linalg.inv(a)), axis=1)) * np.max(np.abs(a) @ np.abs(x) + np.abs(np.asarray(b)))
    assert_roundoff(
        float(np.max(np.abs(x - x_dense))),
        scale=float(scale),
        n_ops=3 * _NF,
        dtype="float64",
        label="sparse_direct.matches_dense",
    )


@pytest.mark.parametrize("skew", [False, True])
def test_residual_at_roundoff_and_reported(skew):
    """Backward error |b - A x| at round-off of (|A||x| + |b|) (Higham 2002, Thm 9.4); residual_norm matches it."""
    sol, em, b = _solve(THETA0, skew)
    a, x, bn = _dense(em), np.asarray(sol.value), np.asarray(b)
    scale = float(np.max(np.abs(a) @ np.abs(x) + np.abs(bn)))
    resid = float(np.max(np.abs(bn - a @ x)))
    label = f"sparse_direct.residual:skew={skew}"
    assert_roundoff(resid, scale=scale, n_ops=3 * _NF, dtype="float64", label=label)
    assert_roundoff(float(sol.residual_norm), scale=scale, n_ops=3 * _NF, dtype="float64", label=label + ".reported")


def test_residual_norm_has_no_tangent():
    """residual_norm is a diagnostic under stop_gradient: its JVP with respect to b is exactly 0."""
    p = _pattern(True)
    em, b = _p1(THETA0, False)
    op = _operator(em)

    def norm(bb):
        return SparseDirect(p, p.values(em)).solve(op, bb).residual_norm

    _, tangent = jax.jvp(norm, (b,), (b,))
    assert float(tangent) == 0.0


def test_x0_ignored_and_interface():
    """SparseDirect implements AbstractLinearSolver; x0 is ignored (direct solve), so the result is bitwise equal."""
    p = _pattern(True)
    em, b = _p1(THETA0, False)
    s = SparseDirect(p, p.values(em))
    assert isinstance(s, AbstractLinearSolver)
    plain = s.solve(_operator(em), b).value
    assert bool(jnp.all(plain == s.solve(_operator(em), b, x0=1e3 * jnp.ones(_NF)).value))


def test_pytree_rhs():
    """A PyTree right-hand side (dict of two blocks) solves the same system as the flat vector."""
    rows, cols, em = _hand()
    p = SparsePattern(rows, cols, jnp.arange(3), (3, 3), symmetric=True)
    _, a = _hand_op(em)
    struct = {"p": jax.ShapeDtypeStruct((1,), jnp.float64), "q": jax.ShapeDtypeStruct((2,), jnp.float64)}

    def mv(y):
        v = a @ jnp.concatenate([y["p"], y["q"]])
        return {"p": v[:1], "q": v[1:]}

    sol = SparseDirect(p, p.values(em)).solve(
        lx.FunctionLinearOperator(mv, struct), {"p": jnp.zeros(1), "q": jnp.asarray([4.0, 4.0])}
    )
    flat = jnp.concatenate([sol.value["p"], sol.value["q"]])
    assert_array_roundoff(flat, np.array([1.0, 2.0, 3.0]), n_ops=9, dtype="float64", label="sparse_direct.pytree")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved_and_jit_equals_eager(dtype):
    """float32 stays float32 and float64 stays float64; the jitted solve equals the eager one to round-off."""
    p = _pattern(False)
    em, b = _p1(THETA0, True, dtype=dtype)

    def run(em, b):
        return SparseDirect(p, p.values(em)).solve(_operator(em), b)

    eager = run(em, b)
    jitted = eqx.filter_jit(run)(em, b)
    assert eager.value.dtype == dtype
    assert jitted.value.dtype == dtype
    assert eager.residual_norm.dtype == dtype
    assert p.values(em).dtype == dtype
    assert eager.value.shape == (_NF,)
    assert_array_roundoff(jitted.value, eager.value, n_ops=3 * _NF, dtype=dtype, label=f"sparse_direct.jit:{dtype}")


def test_no_retrace():
    """Repeated jitted solves with the same shapes trace once (eqx.debug.assert_max_traces)."""
    p = _pattern(True)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(em, b):
        return SparseDirect(p, p.values(em)).solve(_operator(em), b).value

    em, b = _p1(THETA0, False)
    run(em, b)
    run(2.0 * em, b + 1.0)


@pytest.mark.parametrize("skew", [False, True])
def test_check_grads(skew):
    """Forward and reverse derivatives of the solve (w.r.t. b and the operator coefficients) match differences.

    Implicit function theorem through jax.lax.custom_linear_solve: dx = A^-1 (db - dA x); the factorization values are
    recomputed from the parameters and only select the solve (stop_gradient inside SparseDirect.solve).
    """
    rows, cols, em0 = _hand()
    p = SparsePattern(rows, cols, jnp.arange(3), (3, 3), symmetric=not skew)
    skew_part = jnp.asarray([[[0.0, 0.3], [-0.3, 0.0]]] * 2) if skew else jnp.zeros((2, 2, 2))

    def f(scale, b):
        em = scale * em0 + skew_part
        op, _ = _hand_op(em)
        return SparseDirect(p, p.values(em)).solve(op, b).value

    check_grads(f, (jnp.asarray(1.3), jnp.asarray([0.5, -1.0, 2.0])), order=1, modes=["fwd", "rev"])


def _taylor(skew):
    J = _objective(skew)
    theta0, d = jnp.asarray(THETA0), jnp.asarray(DTHETA)
    J0, dj_jvp = jax.jvp(J, (theta0,), (d,))
    dj_vjp = jnp.vdot(jax.grad(J)(theta0), d)
    label = f"sparse_direct.taylor:skew={skew}"
    assert_roundoff(float(dj_jvp - dj_vjp), scale=float(jnp.abs(dj_jvp)), n_ops=2 * _NF, dtype="float64", label=label)
    hs = [H0 / 2**k for k in range(5)]
    r0, r1 = [], []
    for h in hs:
        jh = J(theta0 + h * d)
        r0.append(float(jnp.abs(jh - J0)))
        r1.append(float(jnp.abs(jh - J0 - h * dj_vjp)))
    assert_taylor_slopes(hs, r0, r1, scale=float(jnp.abs(J0)), label=label)
    ratio = H0 * float(jnp.abs(dj_vjp)) / r1[0]
    assert_positive([ratio - 10.0], scale=10.0, label=label + ".start")


def test_sparse_direct_symmetric_taylor():
    """Taylor remainders of J = sum u^2 / n_f through the symmetric pattern: slopes 1 and 2 (load, kappa, nodes)."""
    _taylor(False)


def test_sparse_direct_nonsymmetric_taylor():
    """Taylor remainders of J = sum u^3 / n_f, skew-perturbed operator through the transposed CSR: slopes 1 and 2."""
    _taylor(True)


@pytest.mark.parametrize("transform", ["vmap", "jacfwd", "jacrev", "hessian"])
def test_batched_transforms_raise(transform):
    """The spsolve primitive has no batching rule: vmap, jacfwd, jacrev, hessian of a SparseDirect objective raise."""
    J = _objective(True)
    theta0 = jnp.asarray(THETA0)
    calls = {
        "vmap": lambda: jax.vmap(J)(jnp.stack([theta0, theta0])),
        "jacfwd": lambda: jax.jacfwd(J)(theta0),
        "jacrev": lambda: jax.jacrev(J)(theta0),
        "hessian": lambda: jax.hessian(J)(theta0),
    }
    with pytest.raises(NotImplementedError, match="spsolve"):
        calls[transform]()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"free": jnp.asarray([2, 0])}, "free"),
        ({"free": jnp.asarray([0, 0, 2])}, "free"),
        ({"free": jnp.asarray([0, 3])}, "free"),
        ({"free": jnp.asarray([-1, 0])}, "free"),
        ({"rows": jnp.asarray([[[0, 0], [1, 5]], [[1, 1], [2, 2]]])}, "rows"),
        ({"cols": jnp.asarray([[[0, 1], [0, -1]], [[1, 2], [1, 2]]])}, "cols"),
        ({"free_cols": jnp.asarray([0, 1])}, "free_cols"),
    ],
)
def test_invalid_config_raises(kwargs, match):
    """A free set not sorted and unique, any index out of range, or a non-square free block raise ValueError."""
    rows, cols, _ = _hand()
    args = {"rows": rows, "cols": cols, "free": jnp.arange(3), **kwargs}
    free_cols = args.pop("free_cols", None)
    with pytest.raises(ValueError, match=match):
        SparsePattern(args["rows"], args["cols"], args["free"], (3, 3), free_cols=free_cols)


def test_rectangular_free_columns():
    """free_cols selects trial columns: rows {0, 1}, columns {1, 2} of A give [[-1, 0], [4, -1]]."""
    rows, cols, em = _hand()
    p = SparsePattern(rows, cols, jnp.asarray([0, 1]), (3, 3), free_cols=jnp.asarray([1, 2]))
    block = scipy.sparse.csr_matrix(
        (np.asarray(p.values(em)), np.asarray(p.indices), np.asarray(p.indptr)), shape=(2, 2)
    ).toarray()
    assert np.array_equal(block, [[-1.0, 0.0], [4.0, -1.0]])

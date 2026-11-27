"""Unit tests for cfdlab.linalg.sparse (BCOO export, wrapping and compressed column probing)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.experimental import sparse as jsparse
from jax.test_util import check_grads

from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.sparse import bcoo_operator, probe_bcoo, to_bcoo
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.unit

N = 9


def _tridiag(n, dtype):
    """Nonsymmetric tridiagonal matrix with distinct entries (diagonal 2, sub -1, super -2)."""
    a = 2.0 * np.eye(n) - 1.0 * np.eye(n, k=-1) - 2.0 * np.eye(n, k=1)
    return jnp.asarray(a, dtype=dtype)


def _tridiag_pattern(n):
    ij = [(i, j) for i in range(n) for j in range(max(0, i - 1), min(n, i + 2))]
    return jnp.asarray(ij, dtype=jnp.int32)


def _colors(n):
    """Columns j and j+3 never share a row of a tridiagonal matrix: color j mod 3 is a valid coloring."""
    return jnp.arange(n, dtype=jnp.int32) % 3


def _dtype_name(dtype):
    return "float32" if dtype == jnp.float32 else "float64"


def test_to_bcoo_hand_value():
    """The 2x3 matrix [[1,0,2],[0,0,3]] has three stored entries and densifies back exactly (BCOO format)."""
    a = jnp.array([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    m = to_bcoo(lx.MatrixLinearOperator(a))
    assert isinstance(m, jsparse.BCOO)
    assert m.shape == (2, 3)
    assert m.nse == 3
    assert_array_roundoff(m.todense(), a, n_ops=1, dtype="float64", label="sparse.to_bcoo.hand")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_to_bcoo_matrix_free_operator_and_dtype(dtype):
    """Materializing a matrix-free tridiagonal operator gives its 3n-2 entries and preserves the dtype."""
    a = _tridiag(N, dtype)
    op = lx.FunctionLinearOperator(lambda v: a @ v, jax.ShapeDtypeStruct((N,), dtype))
    m = to_bcoo(op)
    assert m.nse == 3 * N - 2
    assert m.dtype == dtype
    assert_array_roundoff(
        m.todense(), a, n_ops=N, dtype=_dtype_name(dtype), label=f"sparse.to_bcoo.free:{dtype.__name__}"
    )


def test_bcoo_operator_matvec_tags_and_solve():
    """bcoo_operator applies m @ v, carries the given tags, and feeds DenseLU: x = A^{-1} (A x0) recovers x0."""
    a = _tridiag(N, jnp.float64)
    m = to_bcoo(lx.MatrixLinearOperator(a))
    op = bcoo_operator(m, frozenset({lx.diagonal_tag}))
    assert lx.is_diagonal(op)
    assert op.in_size() == N
    v = jnp.arange(1.0, N + 1.0)
    assert_array_roundoff(op.mv(v), a @ v, n_ops=3, dtype="float64", label="sparse.operator.matvec")
    sol = DenseLU(throw=True).solve(bcoo_operator(m, frozenset()), a @ v)
    assert_array_roundoff(sol.value, v, n_ops=3 * N, dtype="float64", label="sparse.operator.solve")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_bcoo_operator_dtype_jit_vmap(dtype):
    """float32 stays float32; jit equals eager; vmap over vectors equals the stacked matvecs."""
    a = _tridiag(N, dtype)
    op = bcoo_operator(to_bcoo(lx.MatrixLinearOperator(a)), frozenset())
    vs = jnp.asarray(np.random.default_rng(3).uniform(-1.0, 1.0, size=(4, N)), dtype=dtype)
    name = _dtype_name(dtype)
    eager = op.mv(vs[0])
    assert eager.dtype == dtype

    def apply(v):
        return op.mv(v)

    jitted = jax.jit(apply)(vs[0])
    assert_array_roundoff(jitted, eager, n_ops=3, dtype=name, label=f"sparse.operator.jit:{name}")
    batched = jax.vmap(op.mv)(vs)
    assert batched.shape == (4, N)
    assert_array_roundoff(batched, vs @ a.T, n_ops=3, dtype=name, label=f"sparse.operator.vmap:{name}")


def test_bcoo_operator_check_grads_and_no_retrace():
    """The sparse matvec is linear: check_grads passes to order 1 in fwd and rev; repeated jit calls trace once."""
    a = _tridiag(5, jnp.float64)
    op = bcoo_operator(to_bcoo(lx.MatrixLinearOperator(a)), frozenset())
    v = jnp.arange(1.0, 6.0)
    check_grads(op.mv, (v,), order=1, modes=["fwd", "rev"])

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v_):
        return op.mv(v_)

    f = jax.jit(run)
    for k in range(3):
        f(v + k)


def test_bcoo_operator_invalid_config_raises():
    """A three-dimensional BCOO is not a matrix: ValueError naming m (ValueError policy, design section 2)."""
    m3 = jsparse.BCOO.fromdense(jnp.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="m must be a 2D"):
        bcoo_operator(m3, frozenset())


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_probe_bcoo_recovers_tridiagonal_with_three_matvecs(dtype):
    """Compressed column probing (Curtis-Powell-Reid 1974): 3 colors recover all 3n-2 entries of a tridiagonal A."""
    a = _tridiag(N, dtype)
    calls = []

    def matvec(v):
        calls.append(1)
        return a @ v

    op = lx.FunctionLinearOperator(matvec, jax.ShapeDtypeStruct((N,), dtype))
    m = probe_bcoo(op, _colors(N), _tridiag_pattern(N))
    assert len(calls) == 1  # one vmapped trace of the matvec covers all colors: n_colors = 3 probe vectors
    assert m.shape == (N, N)
    assert m.nse == 3 * N - 2
    assert m.dtype == dtype
    assert_array_roundoff(
        m.todense(), a, n_ops=1, dtype=_dtype_name(dtype), label=f"sparse.probe.tridiag:{dtype.__name__}"
    )


def test_probe_bcoo_rectangular_hand_value():
    """A = [[1,0,2],[0,3,0]], colors [0,0,1]: columns 0 and 1 share a color but no row; all 3 entries recovered."""
    a = jnp.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
    pattern = jnp.array([[0, 0], [0, 2], [1, 1]], dtype=jnp.int32)
    m = probe_bcoo(lx.MatrixLinearOperator(a), jnp.array([0, 0, 1], dtype=jnp.int32), pattern)
    assert m.shape == (2, 3)
    assert_array_roundoff(m.todense(), a, n_ops=1, dtype="float64", label="sparse.probe.rect")


def test_probe_bcoo_jit_vmap_and_no_retrace():
    """Probing under jit (static colors/pattern) equals eager; vmap over matrices equals the loop; one trace."""
    colors, pattern = _colors(N), _tridiag_pattern(N)
    base = _tridiag(N, jnp.float64)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a):
        return probe_bcoo(lx.MatrixLinearOperator(a), colors, pattern).data

    f = jax.jit(run)
    for k in range(3):
        data = f(base * (1.0 + k))
        ref = probe_bcoo(lx.MatrixLinearOperator(base * (1.0 + k)), colors, pattern).data
        assert_array_roundoff(data, ref, n_ops=1, dtype="float64", label=f"sparse.probe.jit:{k}")
    scales = jnp.array([1.0, 2.0, 3.0])
    out = jax.vmap(lambda s: probe_bcoo(lx.MatrixLinearOperator(s * base), colors, pattern).data)(scales)
    assert out.shape == (3, 3 * N - 2)
    assert_array_roundoff(out[1], 2.0 * ref / 3.0, n_ops=1, dtype="float64", label="sparse.probe.vmap")


def test_probe_bcoo_check_grads():
    """probe_bcoo is linear in the operator entries: fwd and rev derivatives w.r.t. the matrix pass check_grads."""
    colors, pattern = _colors(5), _tridiag_pattern(5)
    check_grads(
        lambda a: probe_bcoo(lx.MatrixLinearOperator(a), colors, pattern).data,
        (_tridiag(5, jnp.float64),),
        order=1,
        modes=["fwd", "rev"],
    )


@pytest.mark.parametrize(
    ("colors", "pattern", "match"),
    [
        pytest.param([0, 0, 1], [[0, 0], [0, 1], [1, 2]], "sharing a row", id="shared_row"),
        pytest.param([0, 1], [[0, 0]], "colors must have shape", id="colors_shape"),
        pytest.param([0, -1, 1], [[0, 0]], "non-negative", id="negative_color"),
        pytest.param([0, 1, 2], [[0, 3]], "out of range", id="pattern_range"),
    ],
)
def test_invalid_config_raises(colors, pattern, match):
    """probe_bcoo raises ValueError for a color conflict, wrong colors shape, negative color, bad pattern index."""
    a = jnp.array([[1.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    with pytest.raises(ValueError, match=match):
        probe_bcoo(lx.MatrixLinearOperator(a), jnp.array(colors, dtype=jnp.int32), jnp.array(pattern, dtype=jnp.int32))

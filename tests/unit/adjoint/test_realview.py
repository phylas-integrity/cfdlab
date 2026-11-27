"""cfdlab.adjoint.realview: the real view of a state PyTree (Phase 11 contract sections 2.2 and 3.1).

Sections: helpers, hand values and layout, bitwise round trips (real, complex, mixed, Hypothesis), the inner
product identity, the adjoint pair under ``jax.linear_transpose``, validation, jit/vmap/dtype/AD/retracing.
"""

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from cfdlab.adjoint.realview import flatten_real
from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit


class _MACLike(NamedTuple):
    """Five-leaf staggered state shaped like ``MACState`` (face velocities, pressure, scalar, time)."""

    u: jax.Array
    v: jax.Array
    p: jax.Array
    theta: jax.Array
    t: jax.Array


def _mac_like(seed: int, dtype: Any = np.float64) -> _MACLike:
    """Return a random MAC-like state (NumPy generator, so building test data costs no XLA compiles)."""
    rng = np.random.default_rng(seed)
    shapes = ((17, 16), (16, 17), (16, 16), (16, 16), ())
    return _MACLike(*(jnp.asarray(rng.standard_normal(sh).astype(dtype)) for sh in shapes))


def _spectral(seed: int, dtype: Any = np.complex128) -> jax.Array:
    """Return a ``(32, 17)`` complex coefficient array (the rfft2 layout of a 32 x 32 spectral state)."""
    rng = np.random.default_rng(seed)
    return jnp.asarray((rng.standard_normal((32, 17)) + 1j * rng.standard_normal((32, 17))).astype(dtype))


def _mixed(seed: int) -> dict[str, Any]:
    """Return a tree mixing complex128, float64, float32 and complex64 leaves."""
    rng = np.random.default_rng(seed + 1000)
    return {
        "a": _spectral(seed),
        "b": jnp.asarray(rng.standard_normal((3, 4))),
        "c": (jnp.asarray(rng.standard_normal(5).astype(np.float32)), _spectral(seed + 1, np.complex64)[:2, :3]),
    }


def _assert_trees_bitwise(a: Any, b: Any) -> None:
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    assert ta == tb
    for xa, ya in zip(la, lb, strict=True):
        x, y = np.asarray(xa), np.asarray(ya)
        assert x.dtype == y.dtype
        assert x.shape == y.shape
        np.testing.assert_array_equal(x, y)


def _real_tree_sum(a: Any, b: Any) -> tuple[float, float]:
    """``Re sum conj(a) b`` over all leaves (NumPy float64) and the summed magnitude of its terms."""
    total, scale = 0.0, 0.0
    for xa, ya in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(xa).astype(np.complex128), np.asarray(ya).astype(np.complex128)
        rr, ii = x.real * y.real, x.imag * y.imag
        total += float(np.sum(rr) + np.sum(ii))
        scale += float(np.sum(np.abs(rr)) + np.sum(np.abs(ii)))
    return total, scale


# ---------------------------------------------------------------- hand values and layout


def test_hand_value_layout():
    """Section 2.2 layout: leaves in jax.tree.leaves order, real leaf raveled, complex leaf as real then imag."""
    tree = {"a": jnp.asarray([1.0 + 2.0j, 3.0 + 4.0j]), "b": jnp.asarray([[5.0], [6.0]])}
    x, unflatten = flatten_real(tree)
    np.testing.assert_array_equal(np.asarray(x), np.asarray([1.0, 3.0, 2.0, 4.0, 5.0, 6.0]))
    assert x.dtype == jnp.float64
    _assert_trees_bitwise(unflatten(x), tree)


def test_hand_value_complex_matrix_row_major():
    """A complex 2 x 2 leaf is raveled row-major (C order) in both its real and its imaginary block."""
    a = jnp.asarray([[1.0 + 5.0j, 2.0 + 6.0j], [3.0 + 7.0j, 4.0 + 8.0j]])
    x, _ = flatten_real(a)
    np.testing.assert_array_equal(np.asarray(x), np.arange(1.0, 9.0))


def test_length_counts_complex_twice():
    """The real-view length is sum(size) over real leaves plus 2 sum(size) over complex leaves."""
    tree = _mixed(3)
    x, _ = flatten_real(tree)
    expected = sum(2 * a.size if jnp.iscomplexobj(a) else a.size for a in jax.tree.leaves(tree))
    assert x.shape == (expected,)


# ---------------------------------------------------------------- round trips


def test_round_trip_mac_like_bitwise():
    """unflatten(flatten_real(s)) equals s bitwise for the MACState-like five-leaf real tree (section 2.2)."""
    s = _mac_like(0)
    x, unflatten = flatten_real(s)
    _assert_trees_bitwise(unflatten(x), s)


def test_round_trip_spectral_bitwise():
    """unflatten(flatten_real(s)) equals s bitwise for the (32, 17) complex spectral state (section 2.2)."""
    s = _spectral(1)
    x, unflatten = flatten_real(s)
    assert x.shape == (2 * 32 * 17,)
    _assert_trees_bitwise(unflatten(x), s)


def test_round_trip_mixed_bitwise():
    """Mixed real and complex leaves of float32/float64 precision round-trip bitwise with their dtypes."""
    s = _mixed(2)
    x, unflatten = flatten_real(s)
    assert x.dtype == jnp.float64
    _assert_trees_bitwise(unflatten(x), s)


def test_unflatten_new_vector_has_tree_layout():
    """The map unflatten sends any vector of the right length to a tree of the original structure, shapes and dtypes."""
    s = _mixed(4)
    x, unflatten = flatten_real(s)
    y = jnp.arange(x.size, dtype=x.dtype)
    rebuilt = unflatten(y)
    assert jax.tree.structure(rebuilt) == jax.tree.structure(s)
    for a, b in zip(jax.tree.leaves(rebuilt), jax.tree.leaves(s), strict=True):
        assert a.shape == b.shape
        assert a.dtype == b.dtype
    np.testing.assert_array_equal(np.asarray(flatten_real(rebuilt)[0]), np.asarray(y))


_SHAPE = st.lists(st.integers(min_value=1, max_value=4), min_size=0, max_size=3)
_KIND = st.sampled_from(["float32", "float64", "complex64", "complex128"])


@pytest.mark.slow
@given(shapes=st.lists(_SHAPE, min_size=1, max_size=4), kinds=st.lists(_KIND, min_size=4, max_size=4))
def test_round_trip_property(shapes: Any, kinds: Any):
    """Property: the round trip is bitwise for any list of leaves of any shape and inexact dtype (section 2.2)."""
    rng = np.random.default_rng(len(shapes) * 7 + sum(len(s) for s in shapes))
    leaves = []
    for shape, kind in zip(shapes, kinds, strict=False):
        a = rng.standard_normal(tuple(shape))
        if kind.startswith("complex"):
            a = a + 1j * rng.standard_normal(tuple(shape))
        leaves.append(jnp.asarray(a.astype(kind)))
    x, unflatten = flatten_real(leaves)
    _assert_trees_bitwise(unflatten(x), leaves)


# ---------------------------------------------------------------- inner product and adjoint pair


@pytest.mark.parametrize("which", ["mac_like", "spectral", "mixed"])
def test_vdot_equals_real_part_of_hermitian_product(which: str):
    """vdot(flatten_real(a), flatten_real(b)) = Re sum conj(a) b: the real view is an isometry of C^n onto R^2n."""
    make = {"mac_like": _mac_like, "spectral": _spectral, "mixed": _mixed}[which]
    a, b = make(10), make(11)
    xa, xb = flatten_real(a)[0], flatten_real(b)[0]
    lhs = float(jnp.vdot(xa, xb))
    rhs, scale = _real_tree_sum(a, b)
    assert_roundoff(lhs - rhs, scale=scale, n_ops=int(xa.size), dtype="float64", label=f"realview_vdot_{which}")


def test_linear_transpose_of_unflatten_real_tree():
    """For a real tree, jax.linear_transpose(unflatten) equals flatten_real bitwise (adjoint pair of a permutation)."""
    s = _mac_like(20)
    x, unflatten = flatten_real(s)
    c = _mac_like(21)
    (xt,) = jax.linear_transpose(unflatten, x)(c)
    np.testing.assert_array_equal(np.asarray(xt), np.asarray(flatten_real(c)[0]))


@pytest.mark.parametrize("which", ["spectral", "mixed"])
def test_linear_transpose_of_unflatten_complex_tree(which: str):
    """Complex tree: jax.linear_transpose(unflatten)(c) = flatten_real(conj(c)) bitwise.

    JAX transposes with the bilinear pairing Re sum(c y) (``lax.complex`` transposes to ``(real t, -imag t)``), so
    under the Hermitian pairing Re sum(conj(c) y) of the vdot test the adjoint of unflatten is flatten_real.
    """
    make = {"spectral": _spectral, "mixed": _mixed}[which]
    s, c = make(22), make(23)
    x, unflatten = flatten_real(s)
    (xt,) = jax.linear_transpose(unflatten, x)(c)
    np.testing.assert_array_equal(np.asarray(xt), np.asarray(flatten_real(jax.tree.map(jnp.conj, c))[0]))


@pytest.mark.parametrize("which", ["mac_like", "spectral", "mixed"])
def test_grad_of_hermitian_pairing_is_flatten_real(which: str):
    """Riesz representer: grad_x Re sum conj(c) unflatten(x) = flatten_real(c) bitwise (real-vector derivative)."""
    make = {"mac_like": _mac_like, "spectral": _spectral, "mixed": _mixed}[which]
    s, c = make(24), make(25)
    x, unflatten = flatten_real(s)

    def pairing(y: jax.Array) -> jax.Array:
        terms = jax.tree.map(lambda ci, zi: jnp.sum(jnp.real(jnp.conj(ci) * zi)), c, unflatten(y))
        return sum(jax.tree.leaves(terms), jnp.zeros((), y.dtype))

    g = jax.grad(pairing)(x)
    np.testing.assert_array_equal(np.asarray(g), np.asarray(flatten_real(c)[0]))


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "rule",
    ["integer_leaf", "boolean_leaf", "python_int_leaf", "empty_dict", "none_tree", "empty_integer_leaf"],
)
def test_invalid_config_raises(rule: str):
    """A leaf that is not inexact (integer, boolean) or an empty tree raises ValueError naming ``tree``."""
    tree = {
        "integer_leaf": {"a": jnp.zeros(3), "n": jnp.arange(3)},
        "boolean_leaf": [jnp.zeros(2), jnp.asarray([True, False])],
        "python_int_leaf": (jnp.zeros(2), 3),
        "empty_dict": {},
        "none_tree": None,
        "empty_integer_leaf": [jnp.zeros((0,)), jnp.zeros((0,), jnp.int32)],
    }[rule]
    with pytest.raises(ValueError, match="tree"):
        flatten_real(tree)


@pytest.mark.parametrize("shape", [(5,), (7,)])
def test_unflatten_wrong_shape_raises(shape: tuple[int, ...]):
    """The map unflatten rejects a length other than n with ValueError naming ``x`` (jaxtyping checks the rank)."""
    _, unflatten = flatten_real({"a": jnp.zeros(2, jnp.complex128), "b": jnp.zeros(2)})
    with pytest.raises(ValueError, match="x"):
        unflatten(jnp.zeros(shape))


# ---------------------------------------------------------------- jit, vmap, dtype, AD, retracing


@pytest.mark.parametrize("which", ["mac_like", "spectral", "mixed"])
def test_jit_equals_eager(which: str):
    """Jitted and eager calls agree bitwise for flatten_real and for unflatten (slices, reshapes, lax.complex)."""
    make = {"mac_like": _mac_like, "spectral": _spectral, "mixed": _mixed}[which]
    s = make(30)
    x, unflatten = flatten_real(s)
    xj = jax.jit(lambda t: flatten_real(t)[0])(s)
    np.testing.assert_array_equal(np.asarray(xj), np.asarray(x))
    _assert_trees_bitwise(jax.jit(unflatten)(x), unflatten(x))


@pytest.mark.parametrize(
    ("dtype", "real_dtype"),
    [
        (jnp.float32, jnp.float32),
        (jnp.complex64, jnp.float32),
        (jnp.float64, jnp.float64),
        (jnp.complex128, jnp.float64),
    ],
)
def test_dtype_preserved(dtype: Any, real_dtype: Any):
    """float32/complex64 states give a float32 view and float64/complex128 a float64 view; unflatten restores dtype."""
    a = jnp.ones((3, 2), dtype)
    x, unflatten = flatten_real({"a": a, "b": jnp.ones((4,), real_dtype)})
    assert x.dtype == real_dtype
    rebuilt = unflatten(x)
    assert rebuilt["a"].dtype == dtype
    assert rebuilt["b"].dtype == real_dtype


def test_vmap_batches():
    """Batching by vmap over a leading batch axis gives (B, n) views equal bitwise to per-member views, and back."""
    batch = jax.tree.map(lambda *a: jnp.stack(a), *[_mixed(40 + k) for k in range(3)])
    xs = jax.jit(jax.vmap(lambda t: flatten_real(t)[0]))(batch)
    member0 = jax.tree.map(lambda a: a[0], batch)
    x0, unflatten = flatten_real(member0)
    assert xs.shape == (3, x0.size)
    flat_one = jax.jit(lambda t: flatten_real(t)[0])
    for k in range(3):
        member = jax.tree.map(lambda a, k=k: a[k], batch)
        np.testing.assert_array_equal(np.asarray(xs[k]), np.asarray(flat_one(member)))
    _assert_trees_bitwise(jax.jit(jax.vmap(unflatten))(xs), batch)


@pytest.mark.parametrize("which", ["mac_like", "spectral", "mixed64"])
def test_check_grads(which: str):
    """Both maps are linear: forward and reverse derivatives pass check_grads at order 1 (no second derivative).

    The mixed case is float64/complex128 only: finite differences through a float32 leaf are not float64-accurate.
    """
    mixed64 = lambda k: {"a": _spectral(k), "b": _mac_like(k).p}  # noqa: E731
    make = {"mac_like": _mac_like, "spectral": _spectral, "mixed64": mixed64}[which]
    s = make(50)
    x, unflatten = flatten_real(s)
    check_grads(jax.jit(lambda t: flatten_real(t)[0]), (s,), order=1, modes=("fwd", "rev"))
    check_grads(jax.jit(lambda y: flatten_real(unflatten(y))[0]), (x,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes and dtypes trace once (eqx.debug.assert_max_traces)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(t: Any) -> jax.Array:
        x, unflatten = flatten_real(t)
        return flatten_real(unflatten(2.0 * x))[0]

    jr = jax.jit(run)
    for k in range(3):
        jr(_mixed(60 + k))

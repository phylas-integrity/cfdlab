"""cfdlab.fd.central: CentralDifference stencils (Fornberg 1988, doi:10.1090/S0025-5718-1988-0935077-0)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.weights import central_weights
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

ORDERS = [2, 4, 6]
DERIVS = [1, 2]
RNG = np.random.default_rng(20260101)


def _wrap_pad(u, halo):
    """Periodic padding of an array by ``halo`` on every axis."""
    return np.pad(np.asarray(u), [(halo, halo)] * u.ndim, mode="wrap")


def _stretched1(n, halo, beta=1.5):
    return StretchedGrid(shape=(n,), lower=(0.0,), upper=(1.0,), maps=("tanh",), betas=(beta,), halo=halo)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("derivative", DERIVS)
def test_weights_match_merged_fornberg_tables(order, derivative):
    """Offsets and weights are exactly the Fornberg (1988) Table 1 stencil from fd.weights; halo is p/2."""
    s = CentralDifference(order=order, axis=0, derivative=derivative)
    offsets, weights = central_weights(order, derivative)
    assert s.offsets == offsets
    assert s.weights == weights
    assert s.halo == order // 2
    assert s.derivative == derivative


def test_default_derivative_is_first():
    """The contract default derivative is 1."""
    assert CentralDifference(order=4, axis=1).derivative == 1


@pytest.mark.parametrize("order", ORDERS)
def test_hand_value_first_derivative_of_square(order):
    """D1 of u_j = j^2 with h = 1 is exactly 2 i (degree 2 <= p), hand-computable."""
    m = order // 2
    n = 6
    g = UniformGrid(shape=(n,), lower=(0.0,), upper=(float(n),), halo=m)
    j = jnp.arange(-m, n + m, dtype=jnp.float64)
    du = CentralDifference(order=order, axis=0).apply_padded(j**2, g)
    assert du.shape == (n,)
    assert_array_roundoff(du, 2.0 * jnp.arange(n, dtype=jnp.float64), n_ops=order + 1, dtype="float64", label="d1_sq")


@pytest.mark.parametrize("order", ORDERS)
def test_hand_value_second_derivative_of_square(order):
    """D2 of x_j^2 with h = 2 is exactly 2 (degree 2 <= p + 1), hand-computable."""
    m = order // 2
    n = 5
    g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2.0 * n,), halo=m)
    x = 2.0 * jnp.arange(-m, n + m, dtype=jnp.float64)
    d2 = CentralDifference(order=order, axis=0, derivative=2).apply_padded(x**2, g)
    assert_array_roundoff(d2, jnp.full((n,), 2.0), n_ops=order + 1, dtype="float64", label="d2_sq")


def test_hand_value_order2_sequence():
    """Order 2 first derivative of [1, 4, 9, 16, 25] at h = 1 is [(9-1)/2, (16-4)/2, (25-9)/2]."""
    g = UniformGrid(shape=(3,), lower=(0.0,), upper=(3.0,), halo=1)
    du = CentralDifference(order=2, axis=0).apply_padded(jnp.array([1.0, 4.0, 9.0, 16.0, 25.0]), g)
    assert_array_roundoff(du, jnp.array([4.0, 6.0, 8.0]), n_ops=3, dtype="float64", label="d1_hand")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("derivative", DERIVS)
def test_periodic_equals_wrap_padded(order, derivative):
    """apply_periodic equals apply_padded on wrap-padded data (same stencil arithmetic)."""
    n = 16
    m = order // 2
    g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * np.pi,), halo=m)
    u = jnp.asarray(RNG.standard_normal(n))
    s = CentralDifference(order=order, axis=0, derivative=derivative)
    a = s.apply_periodic(u, g)
    b = s.apply_padded(jnp.asarray(_wrap_pad(u, m)), g)
    assert_array_roundoff(a, b, n_ops=1, dtype="float64", label="periodic_vs_padded")


@pytest.mark.parametrize("order", ORDERS)
def test_constant_annihilated_bitwise(order):
    """D 1 = 0 exactly (paired antisymmetric form, free-stream preservation, contract 6.1)."""
    g = UniformGrid(shape=(13,), lower=(0.0,), upper=(1.0,), halo=order // 2)
    u = jnp.full((13,), 0.7345)
    du = CentralDifference(order=order, axis=0).apply_periodic(u, g)
    assert_roundoff(float(jnp.max(jnp.abs(du))), scale=1.0, n_ops=order + 1, dtype="float64", label="d1_const")
    assert float(jnp.max(jnp.abs(du))) == 0.0


@pytest.mark.parametrize("order", ORDERS)
def test_first_derivative_is_skew_adjoint(order):
    """D^T = -D on a periodic grid: <v, D u> = -<D v, u> to round-off (antisymmetric weights)."""
    n = 24
    g = UniformGrid(shape=(n,), lower=(0.0,), upper=(3.0,), halo=order // 2)
    u = jnp.asarray(RNG.standard_normal(n))
    v = jnp.asarray(RNG.standard_normal(n))
    s = CentralDifference(order=order, axis=0)
    lhs = float(jnp.vdot(v, s.apply_periodic(u, g)))
    rhs = -float(jnp.vdot(s.apply_periodic(v, g), u))
    scale = float(jnp.sum(jnp.abs(u * v))) * sum(abs(float(w)) for w in s.weights) / float(g.spacing[0])
    assert_roundoff(lhs - rhs, scale=scale, n_ops=n * (order + 1), dtype="float64", label="skew_adjoint")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("derivative", DERIVS)
@pytest.mark.parametrize("shift", [1, 3, 9])
def test_central_periodic_shift_invariance(order, derivative, shift):
    """D(roll u) = roll(D u) on a periodic grid (translation invariance of a constant-coefficient stencil)."""
    n = 16
    g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2.0,), halo=order // 2)
    u = jnp.asarray(RNG.standard_normal(n))
    s = CentralDifference(order=order, axis=0, derivative=derivative)
    assert_array_roundoff(
        s.apply_periodic(jnp.roll(u, shift), g),
        jnp.roll(s.apply_periodic(u, g), shift),
        n_ops=1,
        dtype="float64",
        label="shift_invariance",
    )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("derivative", DERIVS)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_central_corner_ghosts_unused(order, derivative, axis):
    """Only ghosts along the stencil axis are read: perturbing every corner ghost leaves the output unchanged."""
    m = order // 2
    shape = (7, 6, 5)
    g = UniformGrid(shape=shape, lower=(0.0, 0.0, 0.0), upper=(1.0, 2.0, 3.0), halo=m)
    padded = RNG.standard_normal(tuple(n + 2 * m for n in shape))
    s = CentralDifference(order=order, axis=axis, derivative=derivative)
    base = s.apply_padded(jnp.asarray(padded), g)
    ghost = np.zeros(padded.shape, dtype=int)
    for d, n in enumerate(shape):
        idx = np.arange(n + 2 * m)
        outside = (idx < m) | (idx >= m + n)
        ghost += outside.reshape([-1 if k == d else 1 for k in range(3)]).astype(int)
    perturbed = np.where(ghost >= 2, padded + 1.0e3, padded)
    assert not np.array_equal(perturbed, padded)
    other = s.apply_padded(jnp.asarray(perturbed), g)
    assert float(jnp.max(jnp.abs(other - base))) == 0.0
    assert_array_roundoff(base, other, n_ops=1, dtype="float64", label="corner_ghosts_unused")
    # a face ghost on the stencil axis does matter (the test can fail)
    face_ghost = (ghost == 1) & (np.arange(padded.shape[axis]).reshape([-1 if k == axis else 1 for k in range(3)]) < m)
    face = np.where(face_ghost, padded + 1.0e3, padded)
    assert float(jnp.max(jnp.abs(s.apply_padded(jnp.asarray(face), g) - base))) > 1.0


@pytest.mark.parametrize("order", ORDERS)
def test_multi_axis_and_components(order):
    """Axis selection and trailing component axes: axis=1 on a (6, 8, 2) array equals the per-line 1D result."""
    m = order // 2
    g = UniformGrid(shape=(6, 8), lower=(0.0, 0.0), upper=(1.0, 2.0), halo=m)
    g1 = UniformGrid(shape=(8,), lower=(0.0,), upper=(2.0,), halo=m)
    u = jnp.asarray(RNG.standard_normal((6, 8, 2)))
    out = CentralDifference(order=order, axis=1).apply_periodic(u, g)
    assert out.shape == u.shape
    s1 = CentralDifference(order=order, axis=0)
    for i in range(6):
        for c in range(2):
            assert_array_roundoff(
                out[i, :, c], s1.apply_periodic(u[i, :, c], g1), n_ops=order + 1, dtype="float64", label="line_vs_nd"
            )


def test_padded_all_grid_axes_shape():
    """apply_padded takes data padded by grid.halo on every grid axis and returns the interior shape."""
    g = UniformGrid(shape=(5, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=3)
    out = CentralDifference(order=4, axis=0).apply_padded(jnp.zeros((11, 10, 3)), g)
    assert out.shape == (5, 4, 3)


@pytest.mark.parametrize("shape", [(11, 4, 3), (7, 4, 3), (10, 4, 3), (9, 7, 3), (5, 4, 3), (9, 5, 3)])
def test_padded_wrong_pad_raises_uniform(shape):
    """Strict padding contract (6.3): on UniformGrid any pad other than grid.halo on every axis raises."""
    g = UniformGrid(shape=(5, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=2)
    with pytest.raises(ValueError, match=r"grid\.halo=2"):
        CentralDifference(order=4, axis=0).apply_padded(jnp.zeros(shape), g)


def test_padded_short_over_asymmetric_pad_messages():
    """Short, over and asymmetric (odd) pads on a 1D UniformGrid each raise with the shapes named."""
    g = UniformGrid(shape=(6,), lower=(0.0,), upper=(1.0,), halo=2)
    s = CentralDifference(order=2, axis=0)
    for n in (8, 11, 12, 9):  # short by 2, over by 1, over by 2 per side, asymmetric 2 + 1
        with pytest.raises(ValueError, match="differs from the grid shape"):
            s.apply_padded(jnp.zeros(n), g)
    assert s.apply_padded(jnp.zeros(10), g).shape == (6,)


def test_padded_staggered_rejects_bad_extent():
    """On StaggeredGrid the interior must exceed grid.shape by 0 or 1 per axis; anything else raises."""
    g = StaggeredGrid(shape=(6, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(False, True), halo=1)
    s = CentralDifference(order=2, axis=0)
    assert s.apply_padded(jnp.zeros((9, 6)), g).shape == (7, 4)  # n+1 face axis 0, n axis 1
    assert s.apply_padded(jnp.zeros((8, 6)), g).shape == (6, 4)
    for shape in [(7, 6), (10, 6), (8, 5), (8, 8), (9, 9)]:
        with pytest.raises(ValueError, match=r"0 .* or 1"):
            s.apply_padded(jnp.zeros(shape), g)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("derivative", DERIVS)
def test_staggered_grid_matches_uniform(order, derivative):
    """On a StaggeredGrid the stencil uses its spacing: equals the UniformGrid result on identical data."""
    m = order // 2
    sg = StaggeredGrid(shape=(10, 8), lower=(0.0, 1.0), upper=(2.0, 3.0), periodic=(True, True), halo=m)
    ug = UniformGrid(shape=(10, 8), lower=(0.0, 1.0), upper=(2.0, 3.0), halo=m)
    u = jnp.asarray(RNG.standard_normal((10, 8)))
    for axis in (0, 1):
        s = CentralDifference(order=order, axis=axis, derivative=derivative)
        assert_array_roundoff(
            s.apply_periodic(u, sg), s.apply_periodic(u, ug), n_ops=1, dtype="float64", label=f"stag_axis{axis}"
        )


def test_staggered_wall_axis_face_data():
    """Face-located data on a wall axis (n + 1 points) is differentiated over its n + 1 interior points."""
    m = 1
    g = StaggeredGrid(shape=(6,), lower=(0.0,), upper=(3.0,), periodic=(False,), halo=m)
    xs = jnp.arange(-m, 6 + 1 + m, dtype=jnp.float64) * 0.5
    du = CentralDifference(order=2, axis=0).apply_padded(xs**2, g)
    assert du.shape == (7,)
    assert_array_roundoff(du, jnp.arange(7, dtype=jnp.float64), n_ops=3, dtype="float64", label="stag_face")


@pytest.mark.parametrize("order", ORDERS)
def test_stretched_chain_rule(order):
    """du/dx = (1 / x_xi) du/dxi: equals the unit-interval uniform stencil divided by the analytic Jacobian."""
    m = order // 2
    n = 20
    g = StretchedGrid(shape=(n,), lower=(-1.0,), upper=(2.5,), maps=("tanh",), betas=(1.5,), halo=m)
    ug = UniformGrid(shape=(n,), lower=(0.0,), upper=(1.0,), halo=m)
    u = jnp.asarray(RNG.standard_normal(n))
    s = CentralDifference(order=order, axis=0)
    expected = s.apply_periodic(u, ug) / g.jacobian("cell")[..., 0]
    assert_array_roundoff(s.apply_periodic(u, g), expected, n_ops=order + 2, dtype="float64", label="chain_rule")


def test_stretched_uniform_map_matches_uniform_grid():
    """A 'uniform' StretchedGrid has constant Jacobian L, so it reproduces the UniformGrid derivative."""
    n = 12
    g = StretchedGrid(
        shape=(n, 9), lower=(0.0, 0.0), upper=(3.0, 2.0), maps=("uniform", "uniform"), betas=(0.0, 0.0), halo=2
    )
    ug = UniformGrid(shape=(n, 9), lower=(0.0, 0.0), upper=(3.0, 2.0), halo=2)
    u = jnp.asarray(RNG.standard_normal((n, 9, 2)))
    for axis in (0, 1):
        s = CentralDifference(order=4, axis=axis)
        assert_array_roundoff(
            s.apply_periodic(u, g),
            s.apply_periodic(u, ug),
            n_ops=6,
            dtype="float64",
            label=f"stretched_uniform_{axis}",
        )


def test_stretched_padded_applies_jacobian_per_axis():
    """apply_padded on a 2D StretchedGrid divides by the Jacobian component of the stencil axis only."""
    m = 1
    g = StretchedGrid(shape=(8, 6), lower=(0.0, 0.0), upper=(1.0, 2.0), maps=("tanh", "sinh"), betas=(1.0, 2.0), halo=m)
    ug = UniformGrid(shape=(8, 6), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=m)
    padded = jnp.asarray(RNG.standard_normal((10, 8, 3)))
    jac = g.jacobian("cell")
    for axis in (0, 1):
        s = CentralDifference(order=2, axis=axis)
        # the unit-box UniformGrid has spacing 1/n_axis, the computational spacing of the stretched grid
        expected = s.apply_padded(padded, ug) / jac[..., axis][..., None]
        assert_array_roundoff(
            s.apply_padded(padded, g), expected, n_ops=4, dtype="float64", label=f"stretched_padded_{axis}"
        )


def test_stretched_second_derivative_raises():
    """derivative=2 on a StretchedGrid is not provided in Phase 01 (contract 6.3)."""
    g = _stretched1(8, 1)
    s = CentralDifference(order=2, axis=0, derivative=2)
    with pytest.raises(ValueError, match="StretchedGrid"):
        s.apply_periodic(jnp.zeros(8), g)
    with pytest.raises(ValueError, match="StretchedGrid"):
        s.apply_padded(jnp.zeros(10), g)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"order": 3, "axis": 0}, "order"),
        ({"order": 8, "axis": 0}, "order"),
        ({"order": 2, "axis": -1}, "axis"),
        ({"order": 2, "axis": 0, "derivative": 0}, "derivative"),
        ({"order": 2, "axis": 0, "derivative": 3}, "derivative"),
    ],
)
def test_invalid_static_config_raises(kwargs, match):
    """Invalid order, axis or derivative raises ValueError naming the offending value."""
    with pytest.raises(ValueError, match=match):
        CentralDifference(**kwargs)


def test_invalid_use_raises():
    """Axis beyond grid ndim, too small a grid halo, and wrong shapes raise ValueError."""
    g = UniformGrid(shape=(8,), lower=(0.0,), upper=(1.0,), halo=1)
    with pytest.raises(ValueError, match="axis"):
        CentralDifference(order=2, axis=1).apply_periodic(jnp.zeros(8), g)
    with pytest.raises(ValueError, match="halo"):
        CentralDifference(order=4, axis=0).apply_padded(jnp.zeros(12), g)
    with pytest.raises(ValueError, match="grid axes"):
        CentralDifference(order=2, axis=0).apply_periodic(jnp.zeros(()), g)
    with pytest.raises(ValueError, match="shape"):
        CentralDifference(order=2, axis=0).apply_periodic(jnp.zeros(7), _stretched1(8, 1))
    with pytest.raises(ValueError, match="shape"):
        CentralDifference(order=2, axis=0).apply_padded(jnp.zeros(12), _stretched1(8, 1))


def test_integer_input_rejected_by_type_hook():
    """Jaxtyping rejects integer arrays (floating dtypes only)."""
    g = UniformGrid(shape=(8,), lower=(0.0,), upper=(1.0,), halo=1)
    with pytest.raises(TypeCheckError):
        CentralDifference(order=2, axis=0).apply_periodic(jnp.arange(8), g)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("kind", ["uniform", "stretched", "staggered"])
def test_dtype_preserved_and_jit_equals_eager(dtype, kind):
    """float32 stays float32 and float64 stays float64 on every grid type; jit equals eager."""
    n = 16
    if kind == "uniform":
        g = UniformGrid(shape=(n,), lower=(0.0,), upper=(1.0,), halo=2)
    elif kind == "stretched":
        g = _stretched1(n, 2)
    else:
        g = StaggeredGrid(shape=(n,), lower=(0.0,), upper=(1.0,), periodic=(True,), halo=2)
    u = jnp.asarray(RNG.standard_normal(n), dtype=dtype)
    s = CentralDifference(order=4, axis=0)
    eager = s.apply_periodic(u, g)
    jitted = jax.jit(lambda a: s.apply_periodic(a, g))(u)
    padded_out = s.apply_padded(jnp.pad(u, 2, mode="wrap"), g)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert padded_out.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=1, dtype=str(np.dtype(dtype)), label=f"jit_eager_{kind}")


def test_vmap_batches_over_leading_axis():
    """Vmap over a batch of fields equals the per-sample result."""
    g = UniformGrid(shape=(16,), lower=(0.0,), upper=(1.0,), halo=2)
    s = CentralDifference(order=4, axis=0)
    batch = jnp.asarray(RNG.standard_normal((3, 16)))
    out = jax.vmap(lambda a: s.apply_periodic(a, g))(batch)
    assert out.shape == (3, 16)
    assert_array_roundoff(out[1], s.apply_periodic(batch[1], g), n_ops=1, dtype="float64", label="vmap")


@pytest.mark.parametrize("derivative", DERIVS)
def test_check_grads(derivative):
    """The stencil is linear in u: forward and reverse derivatives to order 2 pass check_grads (float64)."""
    g = UniformGrid(shape=(10,), lower=(0.0,), upper=(1.0,), halo=2)
    s = CentralDifference(order=4, axis=0, derivative=derivative)
    u = jnp.asarray(RNG.standard_normal(10))
    check_grads(lambda a: s.apply_periodic(jnp.asarray(a), g), (u,), order=2, modes=("fwd", "rev"))


def test_check_grads_stretched():
    """The chain-rule path is differentiable in u as well."""
    g = StretchedGrid(shape=(10,), lower=(0.0,), upper=(1.0,), maps=("sinh",), betas=(2.0,), halo=1)
    s = CentralDifference(order=2, axis=0)
    u = jnp.asarray(RNG.standard_normal(10))
    check_grads(lambda a: s.apply_periodic(jnp.asarray(a), g), (u,), order=2, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with the same shapes trace once (eqx.debug.assert_max_traces)."""
    g = UniformGrid(shape=(16,), lower=(0.0,), upper=(1.0,), halo=2)
    s = CentralDifference(order=4, axis=0)

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return s.apply_periodic(u, g)

    jf = jax.jit(f)
    u = jnp.zeros(16)
    jf(u)
    jf(u + 1.0)
    jf(u + 2.0)


def test_stencil_is_a_pytree_without_leaves():
    """Static configuration only: the module has no array leaves and is usable as a jit argument."""
    s = CentralDifference(order=6, axis=1, derivative=2)
    assert jax.tree.leaves(s) == []
    g = UniformGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=3)
    out = jax.jit(lambda st, a: st.apply_periodic(a, g))(s, jnp.ones((8, 8)))
    assert out.shape == (8, 8)


@pytest.mark.parametrize("order", ORDERS)
def test_kickoff_d4_example(order):
    """KICKOFF D4 example runs as written and converges at the design order (Taylor truncation, Fornberg 1988)."""
    levels = {2: (32, 64, 128, 256), 4: (32, 64, 128, 256), 6: (16, 32, 64)}[order]
    hs, errs = [], []
    for n in levels:
        g = UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * jnp.pi,), halo=order // 2)
        x = g.coordinates("cell")[..., 0]
        du = CentralDifference(order=order, axis=0).apply_periodic(jnp.sin(x), g)
        assert du.shape == (n,)
        hs.append(float(g.spacing[0]))
        errs.append(float(jnp.max(jnp.abs(du - jnp.cos(x)))))
    h_fin = hs[-1]
    ref = sum(abs(float(w)) for w in CentralDifference(order=order, axis=0).weights) / h_fin
    assert_convergence_order(hs, errs, expected=float(order), reference_abs=ref, label=f"central{order}_d4_smoke")

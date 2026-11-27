"""Lele (1992) compact first-derivative schemes (doi:10.1016/0021-9991(92)90324-R), criteria P01-C05/C06/C07 support."""

import math
from fractions import Fraction

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.weights import solve_rational
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, unit_roundoff

pytestmark = pytest.mark.unit

F = Fraction
LELE = {4: (F(1, 4), F(3, 2), F(0)), 6: (F(1, 3), F(14, 9), F(1, 9))}  # alpha, a, b


# Coefficients in [-1, 1], zero or at least 1e-6 in magnitude: subnormal products underflow, which is not round-off.
_COEFF = st.floats(-1.0, 1.0).filter(lambda c: c == 0.0 or abs(c) >= 1e-6)


def _grid(n, length=2 * math.pi, halo=2):
    return UniformGrid(shape=(n,), lower=(0.0,), upper=(length,), halo=halo)


def _symbol(order, theta):
    """Return the modified wavenumber kappa of design section 6.8, so that D sin(m x) = kappa(m h) / h cos(m x)."""
    if order == 4:
        return 1.5 * np.sin(theta) / (1 + 0.5 * np.cos(theta))
    return (14 / 9 * np.sin(theta) + np.sin(2 * theta) / 18) / (1 + 2 / 3 * np.cos(theta))


def _dense_cyclic_derivative(order, n, h):
    alpha, a, b = (float(v) for v in LELE[order])
    eye = np.eye(n)
    lhs = eye + alpha * (np.roll(eye, 1, axis=1) + np.roll(eye, -1, axis=1))
    rhs = (a / 2) * (np.roll(eye, 1, axis=1) - np.roll(eye, -1, axis=1))  # row i: +a/2 at column i+1
    rhs = rhs + (b / 4) * (np.roll(eye, 2, axis=1) - np.roll(eye, -2, axis=1))
    return np.linalg.solve(lhs, rhs) / h


@pytest.mark.parametrize("order", [4, 6])
def test_lele_coefficients_from_order_conditions(order):
    """Lele (1992) eq. 2.1.1 Taylor order conditions, solved in exact rationals, reproduce the stored constants."""
    # Odd monomials x^k at x = 0: sum_j lhs_j (x^k)'_j = sum_j w_j j^k with RHS weights -+a/2 (offset +-1) and
    # -+b/4 (offset +-2). That is k * 2 alpha = a + 2^(k-1) b, i.e. 2k alpha - a - 2^(k-1) b = 0 for k >= 3 and
    # 2 alpha - a - b = -1 for k = 1 (the j = 0 term of the LHS contributes 1 only for k = 1).
    ks = (1, 3) if order == 4 else (1, 3, 5)
    n_unknown = len(ks)  # alpha, a, (b)
    rows = tuple(tuple([F(2 * k), F(-1), F(-(2 ** (k - 1)))][:n_unknown]) for k in ks)
    rhs = tuple(F(-1) if k == 1 else F(0) for k in ks)
    sol = solve_rational(rows, rhs)
    alpha, a, b = sol[0], sol[1], (sol[2] if order == 6 else F(0))
    assert (alpha, a, b) == LELE[order]
    op = CompactDifference(order=order, axis=0)
    assert op.lhs == (alpha, F(1), alpha)
    # The next odd monomial is not reproduced (leading truncation error is nonzero).
    k = ks[-1] + 2
    assert 2 * k * alpha != a + 2 ** (k - 1) * b


@pytest.mark.parametrize(
    ("order", "halo", "offsets", "weights"),
    [
        (4, 1, (-1, 1), (F(-3, 4), F(3, 4))),
        (6, 2, (-2, -1, 1, 2), (F(-1, 36), F(-7, 9), F(7, 9), F(1, 36))),
    ],
)
def test_stencil_properties_hand_values(order, halo, offsets, weights):
    """Lele (1992) eq. 2.1.1 hand values: a/2 on offsets +-1, b/4 on +-2 (Pade alpha = 1/4, sixth order alpha = 1/3)."""
    op = CompactDifference(order=order, axis=0)
    assert op.halo == halo
    assert op.rhs_offsets == offsets
    assert op.rhs_weights == weights
    assert op.lhs == (LELE[order][0], F(1), LELE[order][0])
    assert all(isinstance(w, Fraction) for w in op.rhs_weights)


def test_apply_periodic_hand_value():
    """Pade scheme on u = sin(pi i / 2), h = 1: symbol 3/2 sin(t) / (1 + cos(t)/2) at t = pi/2 gives 3/2 cos."""
    g = _grid(4, length=4.0)
    u = jnp.array([0.0, 1.0, 0.0, -1.0])
    du = CompactDifference(order=4, axis=0).apply_periodic(u, g)
    assert_array_roundoff(du, jnp.array([1.5, 0.0, -1.5, 0.0]), n_ops=40, dtype="float64", label="compact4_hand")


@pytest.mark.parametrize("order", [4, 6])
@pytest.mark.parametrize("mode", [1, 2, 3, 5])
def test_trigonometric_symbol_exact(order, mode):
    """Fourier symbol of the compact scheme (Lele 1992 eq. 2.2.1): D sin(m x) = kappa(m h) / h cos(m x) exactly."""
    n = 32
    g = _grid(n)
    h = g.spacing[0]
    x = jnp.arange(n) * h
    du = CompactDifference(order=order, axis=0).apply_periodic(jnp.sin(mode * x), g)
    ref = _symbol(order, mode * h) / h * jnp.cos(mode * x)
    assert_array_roundoff(du, ref, n_ops=10 * n, dtype="float64", label=f"compact{order}_symbol_m{mode}")


@pytest.mark.parametrize("order", [4, 6])
def test_cyclic_solve_matches_dense(order):
    """Sherman-Morrison cyclic tridiagonal solve (doi:10.1214/aoms/1177729893) equals the dense solve of A D = R."""
    n = 11
    g = _grid(n)
    u = jax.random.normal(jax.random.key(3), (n,), dtype=jnp.float64)
    du = CompactDifference(order=order, axis=0).apply_periodic(u, g)
    ref = _dense_cyclic_derivative(order, n, g.spacing[0]) @ np.asarray(u)
    assert_array_roundoff(du, ref, n_ops=10 * n, dtype="float64", label=f"compact{order}_cyclic_vs_dense")


@pytest.mark.parametrize("order", [4, 6])
def test_constant_has_zero_derivative(order):
    """D 1 = 0: the right-hand side is paired antisymmetric and the cyclic solve of 0 is 0."""
    n = 16
    du = CompactDifference(order=order, axis=0).apply_periodic(jnp.full((n,), 3.7), _grid(n))
    assert_roundoff(float(jnp.max(jnp.abs(du))), scale=3.7, n_ops=10 * n, dtype="float64", label=f"compact{order}_D1")


@pytest.mark.parametrize("order", [4, 6])
def test_skew_symmetry(order):
    """Periodic compact D is skew-symmetric (symmetric LHS inverse times antisymmetric RHS): D + D^T = 0."""
    n = 12
    g = _grid(n)
    op = CompactDifference(order=order, axis=0)
    mat = jax.vmap(lambda e: op.apply_periodic(e, g))(jnp.eye(n))  # row i = D e_i = column i of D
    assert_roundoff(
        float(jnp.max(jnp.abs(mat + mat.T))),
        scale=float(jnp.max(jnp.abs(mat))),
        n_ops=10 * n,
        dtype="float64",
        label=f"compact{order}_skew",
    )


@pytest.mark.parametrize("order", [4, 6])
def test_shift_invariance(order):
    """Constant-coefficient periodic operator commutes with the cyclic shift: D(roll u) = roll(D u)."""
    n = 14
    g = _grid(n)
    op = CompactDifference(order=order, axis=0)
    u = jax.random.normal(jax.random.key(5), (n,), dtype=jnp.float64)
    assert_array_roundoff(
        op.apply_periodic(jnp.roll(u, 3), g),
        jnp.roll(op.apply_periodic(u, g), 3),
        n_ops=10 * n,
        dtype="float64",
        label=f"compact{order}_shift",
    )


@pytest.mark.parametrize("order", [4, 6])
def test_axis_and_trailing_components(order):
    """Axis selection: axis 1 of a 2D field with a trailing component axis equals the 1D result per line."""
    n0, n1 = 5, 12
    g = UniformGrid(shape=(n0, n1), lower=(0.0, 0.0), upper=(1.0, 2 * math.pi), halo=2)
    u = jax.random.normal(jax.random.key(7), (n0, n1, 2), dtype=jnp.float64)
    out = CompactDifference(order=order, axis=1).apply_periodic(u, g)
    assert out.shape == u.shape
    op0 = CompactDifference(order=order, axis=0)
    g1 = _grid(n1)
    ref = jnp.stack([jnp.stack([op0.apply_periodic(u[i, :, c], g1) for c in range(2)], axis=-1) for i in range(n0)])
    assert_array_roundoff(out, ref, n_ops=10 * n1, dtype="float64", label=f"compact{order}_axis1")
    # Axis 0 (spacing 1/n0) equals the transposed axis-1 computation on the transposed grid.
    out0 = op0.apply_periodic(u, g)
    gt = UniformGrid(shape=(n1, n0), lower=(0.0, 0.0), upper=(2 * math.pi, 1.0), halo=2)
    ref0 = jnp.swapaxes(CompactDifference(order=order, axis=1).apply_periodic(jnp.swapaxes(u, 0, 1), gt), 0, 1)
    assert_array_roundoff(out0, ref0, n_ops=10 * n0, dtype="float64", label=f"compact{order}_axis0")


def test_staggered_grid_periodic_axis():
    """A periodic StaggeredGrid axis (n_d points) is accepted and agrees with the UniformGrid result."""
    n = 12
    sg = StaggeredGrid(shape=(n,), lower=(0.0,), upper=(2 * math.pi,), periodic=(True,), halo=2)
    u = jax.random.normal(jax.random.key(9), (n,), dtype=jnp.float64)
    op = CompactDifference(order=6, axis=0)
    assert_array_roundoff(
        op.apply_periodic(u, sg),
        op.apply_periodic(u, _grid(n)),
        n_ops=10 * n,
        dtype="float64",
        label="compact6_staggered",
    )


@pytest.mark.parametrize("order", [4, 6])
def test_dtype_jit_vmap(order):
    """float32 stays float32 and float64 stays float64; jit equals eager; vmap equals the per-sample map."""
    n = 16
    g = _grid(n)
    op = CompactDifference(order=order, axis=0)
    u = jax.random.normal(jax.random.key(1), (n,), dtype=jnp.float64)
    du64 = op.apply_periodic(u, g)
    for dt, label in ((jnp.float32, "f32"), (jnp.float64, "f64")):
        du = op.apply_periodic(u.astype(dt), g)
        assert du.dtype == dt
        assert du.shape == (n,)
        dj = jax.jit(lambda v: op.apply_periodic(v, g))(u.astype(dt))
        assert dj.dtype == dt
        assert_array_roundoff(dj, du, n_ops=10 * n, dtype=dt, label=f"compact{order}_jit_{label}")
    batch = jax.random.normal(jax.random.key(2), (3, n), dtype=jnp.float64)
    vm = jax.vmap(lambda v: op.apply_periodic(v, g))(batch)
    assert vm.shape == (3, n)
    ref = jnp.stack([op.apply_periodic(batch[i], g) for i in range(3)])
    assert_array_roundoff(vm, ref, n_ops=10 * n, dtype="float64", label=f"compact{order}_vmap")
    f32 = op.apply_periodic(u.astype(jnp.float32), g)
    assert_array_roundoff(f32, du64, n_ops=10 * n, dtype="float32", label=f"compact{order}_f32_vs_f64")


@pytest.mark.slow
@pytest.mark.parametrize("order", [4, 6])
def test_check_grads(order):
    """The linear operator is differentiable: jax.test_util.check_grads, orders 1 and 2, fwd and rev (float64)."""
    n = 9
    g = _grid(n)
    op = CompactDifference(order=order, axis=0)
    u = jax.random.normal(jax.random.key(4), (n,), dtype=jnp.float64)
    check_grads(lambda v: op.apply_periodic(jnp.asarray(v), g), (u,), order=2, modes=["fwd", "rev"])
    # Linearity: the Jacobian is the dense operator, so a jvp along e_2 is column 2.
    col = jax.jvp(lambda v: op.apply_periodic(v, g), (u,), (jnp.eye(n)[2],))[1]
    ref = _dense_cyclic_derivative(order, n, g.spacing[0])[:, 2]
    assert_array_roundoff(col, ref, n_ops=10 * n, dtype="float64", label=f"compact{order}_jacobian")


def test_no_retracing():
    """Repeated calls with the same static configuration and shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid(16)
    op = CompactDifference(order=6, axis=0)

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(v):
        return op.apply_periodic(v, g)

    jf = jax.jit(f)
    u = jnp.ones(16)
    for k in range(3):
        jf(u + k)


@pytest.mark.parametrize("order", [4, 6])
def test_relation_residual_exact_for_polynomials(order):
    """Lele (1992) order conditions: LHS(f') - RHS(f) vanishes at round-off for polynomials of degree <= p."""
    op = CompactDifference(order=order, axis=0)
    pad = op.halo
    n = 16
    g = _grid(n, length=2.0)
    h = g.spacing[0]
    x = -1.0 + (np.arange(n + 2 * pad) - pad + 0.5) * h  # cell centers on [-1, 1] with ghost layer
    alpha = float(LELE[order][0])
    sum_abs_w = float(sum(abs(w) for w in op.rhs_weights))

    @given(st.lists(_COEFF, min_size=1, max_size=order + 1))
    def check(coeffs):
        poly = np.polynomial.Polynomial(coeffs)
        f, df = poly(x), poly.deriv()(x)
        res = op.relation_residual(jnp.asarray(f), jnp.asarray(df), g)
        scale = (1 + 2 * alpha) * np.max(np.abs(df)) + sum_abs_w * np.max(np.abs(f)) / h
        assert res.shape == (n,)
        assert_roundoff(
            float(jnp.max(jnp.abs(res))),
            scale=float(scale),
            n_ops=10,
            dtype="float64",
            label=f"compact{order}_relation_exact",
        )

    check()


@pytest.mark.parametrize("order", [4, 6])
def test_relation_residual_not_exact_above_p(order):
    """Truncation error: x^(p+1) violates the relation well above its round-off bound u sum|w| max|f| / h."""
    op = CompactDifference(order=order, axis=0)
    pad = op.halo
    g = _grid(16, length=2.0)
    h = g.spacing[0]
    x = -1.0 + (np.arange(16 + 2 * pad) - pad + 0.5) * h
    k = order + 1
    res = op.relation_residual(jnp.asarray(x**k), jnp.asarray(k * x ** (k - 1)), g)
    bound = unit_roundoff("float64") * float(sum(abs(w) for w in op.rhs_weights)) * np.max(np.abs(x**k)) / h
    assert float(jnp.max(jnp.abs(res))) > 1000 * bound


@pytest.mark.parametrize("order", [4, 6])
def test_relation_residual_matches_apply_periodic(order):
    """The periodic solution satisfies the relation: residual of wrapped f and wrapped D f is round-off."""
    n = 16
    g = _grid(n)
    op = CompactDifference(order=order, axis=0)
    u = jax.random.normal(jax.random.key(11), (n,), dtype=jnp.float64)
    du = op.apply_periodic(u, g)
    p = op.halo
    res = op.relation_residual(jnp.pad(u, p, mode="wrap"), jnp.pad(du, p, mode="wrap"), g)
    h = g.spacing[0]
    scale = float(jnp.max(jnp.abs(du))) * 1.5 + float(jnp.max(jnp.abs(u))) * 3 / h
    assert_roundoff(
        float(jnp.max(jnp.abs(res))),
        scale=scale,
        n_ops=10 * n,
        dtype="float64",
        label=f"compact{order}_relation_periodic",
    )


def test_relation_residual_shape_and_dtype():
    """relation_residual returns the interior (size minus 2 halo) on the chosen axis and keeps float32."""
    op = CompactDifference(order=4, axis=1)
    g = UniformGrid(shape=(3, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    f = jnp.ones((3, 10), dtype=jnp.float32)
    res = op.relation_residual(f, f, g)
    assert res.shape == (3, 8)
    assert res.dtype == jnp.float32


@pytest.mark.parametrize("order", [2, 3, 5, 8, 0, -4])
def test_invalid_order_raises(order):
    """Only the Lele schemes of order 4 and 6 are supported."""
    with pytest.raises(ValueError, match=str(order)):
        CompactDifference(order=order, axis=0)


def test_invalid_axis_raises():
    """A negative axis is invalid static configuration."""
    with pytest.raises(ValueError, match="-1"):
        CompactDifference(order=4, axis=-1)


def test_invalid_runtime_arguments_raise():
    """Shape and grid mismatches raise ValueError naming the offending value."""
    op = CompactDifference(order=6, axis=0)
    g = _grid(16)
    with pytest.raises(ValueError, match="axis"):
        CompactDifference(order=4, axis=1).apply_periodic(jnp.ones(16), g)
    with pytest.raises(ValueError, match="16"):
        op.apply_periodic(jnp.ones(15), g)
    with pytest.raises(ValueError, match="4"):
        op.apply_periodic(jnp.ones(4), _grid(4))
    wall = StaggeredGrid(shape=(8,), lower=(0.0,), upper=(1.0,), periodic=(False,), halo=1)
    with pytest.raises(ValueError, match="periodic"):
        op.apply_periodic(jnp.ones(8), wall)
    with pytest.raises(ValueError, match="shape"):
        op.relation_residual(jnp.ones(12), jnp.ones(11), g)
    with pytest.raises(ValueError, match="4"):
        op.relation_residual(jnp.ones(4), jnp.ones(4), g)

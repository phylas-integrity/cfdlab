"""cfdlab.spectral.chebyshev: differentiation matrices, DCT-I transforms, Dirichlet collocation (P06-C01 part)."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import numpy.polynomial.chebyshev as npc
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractOperator, Field
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.spectral.chebyshev import (
    ChebyshevDerivative,
    ChebyshevDirichletProblem,
    chebyshev_coefficients,
    chebyshev_differentiation_matrix,
    chebyshev_values,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _grid(n: int, lower: float = -1.0, upper: float = 1.0) -> ChebyshevGrid:
    return ChebyshevGrid(shape=(n,), lower=(lower,), upper=(upper,))


def _nodes(n: int) -> np.ndarray:
    return np.asarray(_grid(n).coordinates("node")[:, 0])


def _exact_phase_values(a: np.ndarray) -> np.ndarray:
    """Values of sum_k a_k T_k at the ascending nodes x_j = cos(pi (N - j) / N) with exact integer phases."""
    n = a.size - 1
    j = np.arange(n + 1)
    k = np.arange(n + 1)
    phase = (np.outer(n - j, k)) % (2 * n)
    return np.cos(np.pi * phase / n) @ a


# ---------------------------------------------------------------------------------------------
# P06-C01 criterion tests
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("n", [4, 8, 16, 32, 64])
def test_derivative_exact_polynomial(n, m):
    """Chebyshev collocation differentiation is exact on polynomials of degree N (Trefethen 2000, ch. 6).

    Random Chebyshev series of degree N (default_rng(0)); exact derivative by numpy chebder; both series
    evaluated with exact integer phases (chebval rounding dominated the defect, ratio 0.42 at N = 32);
    forward error scale max_i (|D|^m |u|)_i, n_ops = m (N + 1).
    """
    g = _grid(n)
    a = np.random.default_rng(0).standard_normal(n + 1)
    u = _exact_phase_values(a)
    du = _exact_phase_values(np.concatenate([npc.chebder(a, m), np.zeros(m)]))
    dm = np.asarray(chebyshev_differentiation_matrix(g, 0, m))
    d1 = np.abs(np.asarray(chebyshev_differentiation_matrix(g, 0, 1)))
    bound = np.abs(u)
    for _ in range(m):
        bound = d1 @ bound
    assert_roundoff(
        float(np.max(np.abs(dm @ u - du))),
        scale=float(np.max(bound)),
        n_ops=m * (n + 1),
        dtype="float64",
        label=f"cheb_D{m}_N{n}",
    )


@pytest.mark.parametrize("n", [4, 16, 64, 256, 1024])
def test_transform_roundtrip(n):
    """DCT-I transform pair is exact on Chebyshev series of degree N: coefficients(values(a)) = a, values(a) = u."""
    a = np.random.default_rng(1).standard_normal(n + 1)
    v = _exact_phase_values(a)
    scale = float(np.sum(np.abs(a)))
    n_ops = 2 * math.ceil(math.log2(2 * n)) + 2
    got_a = chebyshev_coefficients(jnp.asarray(v))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got_a) - a))), scale=scale, n_ops=n_ops, dtype="float64", label=f"cheb_coef_N{n}"
    )
    got_v = chebyshev_values(jnp.asarray(a))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got_v) - v))), scale=scale, n_ops=n_ops, dtype="float64", label=f"cheb_val_N{n}"
    )


@pytest.mark.parametrize("n", [8, 16, 32, 48])
def test_collocation_exact_on_polynomial(n):
    """Dirichlet collocation of u'' = f is exact for u = (1 - x^2) q(x), deg q = N - 2 (forward-error bound).

    Scale ||A^{-1}||_inf max_i (|A| |u| + |b|)_i on the interior system (Higham 2002, Thm 7.4), n_ops = N + 1.
    """
    g = _grid(n)
    q = np.random.default_rng(2).standard_normal(n - 1)
    u_c = npc.chebmul(npc.chebsub([1.0], npc.chebmulx(npc.chebmulx([1.0]))), q)
    x = _nodes(n)
    u = npc.chebval(x, u_c)
    u[0] = 0.0
    u[-1] = 0.0
    f = npc.chebval(x, npc.chebder(u_c, 2))
    prob = ChebyshevDirichletProblem(grid=g)
    got = prob.solve(jnp.asarray(f), DenseLU(throw=True))
    a = np.asarray(prob.operator(jnp.float64).as_matrix())
    ui, bi = u[1:-1], f[1:-1]
    scale = float(np.max(np.abs(np.linalg.inv(a)).sum(axis=1)) * np.max(np.abs(a) @ np.abs(ui) + np.abs(bi)))
    assert_roundoff(
        float(np.max(np.abs(np.asarray(got) - u))), scale=scale, n_ops=n + 1, dtype="float64", label=f"cheb_colloc_N{n}"
    )


# ---------------------------------------------------------------------------------------------
# D4 checklist
# ---------------------------------------------------------------------------------------------


def test_differentiation_matrix_hand_values_n2():
    """N = 2 on ascending nodes (-1, 0, 1): D = [[-3/2, 2, -1/2], [-1/2, 0, 1/2], [1/2, -2, 3/2]] (Trefethen 2000)."""
    d = chebyshev_differentiation_matrix(_grid(2))
    expected = [[-1.5, 2.0, -0.5], [-0.5, 0.0, 0.5], [0.5, -2.0, 1.5]]
    assert d.shape == (3, 3)
    assert_array_roundoff(d, expected, n_ops=4, dtype="float64", label="cheb_D_N2")
    d2 = chebyshev_differentiation_matrix(_grid(2), order=2)
    assert_array_roundoff(d2, np.asarray(expected) @ np.asarray(expected), n_ops=8, dtype="float64", label="D2_N2")


def test_differentiation_matrix_mapped_interval_and_axis():
    """Affine map to [0, 4]: D scales by 2 / (upper - lower); d/dx x^3 = 3 x^2 exactly; axis selects N_d and bounds."""
    g = ChebyshevGrid(shape=(5, 6), lower=(-1.0, 0.0), upper=(1.0, 4.0))
    d = np.asarray(chebyshev_differentiation_matrix(g, axis=1))
    assert d.shape == (7, 7)
    y = np.asarray(g.coordinates("node")[0, :, 1])
    assert_array_roundoff(d @ y**3, 3 * y**2, n_ops=14, dtype="float64", label="cheb_mapped_cubic")
    d4 = np.asarray(chebyshev_differentiation_matrix(g, axis=1, order=4))
    assert_roundoff(
        float(np.max(np.abs(d4 @ y**3))),
        scale=float(np.max(np.abs(d4)) * 64),
        n_ops=28,
        dtype="float64",
        label="D4_cubic",
    )


def test_negative_sum_rule_and_constants():
    """Negative-sum diagonal (Weideman and Reddy 2000): every row of D sums to zero, so D 1 = 0 at round-off."""
    for n in (4, 9, 16, 33):
        d = np.asarray(chebyshev_differentiation_matrix(_grid(n)))
        assert_roundoff(
            float(np.max(np.abs(d.sum(axis=1)))),
            scale=float(np.max(np.abs(d))),
            n_ops=n + 1,
            dtype="float64",
            label=f"cheb_rowsum_N{n}",
        )


def test_transform_hand_values():
    """T_0 + 2 T_1 - T_2 at nodes (-1, -cos(pi/3)...) round-trips; constant 1 has a = (1, 0, ..., 0)."""
    a = jnp.asarray([1.0, 2.0, -1.0, 0.0, 0.0])
    v = chebyshev_values(a)
    x = _nodes(4)
    assert_array_roundoff(v, 1 + 2 * x - (2 * x**2 - 1), n_ops=8, dtype="float64", label="cheb_val_hand")
    ones = chebyshev_coefficients(jnp.ones(7))
    assert_array_roundoff(ones, np.eye(7)[0], n_ops=8, dtype="float64", label="cheb_coef_const")


def test_dtypes_jit_vmap():
    """float32 stays float32; jit equals eager; vmap over batches of values equals the per-sample transform."""
    a = jnp.asarray(np.random.default_rng(3).standard_normal((4, 9)))
    for dtype in (jnp.float32, jnp.float64):
        assert chebyshev_coefficients(a[0].astype(dtype)).dtype == dtype
        assert chebyshev_values(a[0].astype(dtype)).dtype == dtype
        assert chebyshev_differentiation_matrix(_grid(8)).dtype == jnp.float64
    vm = jax.vmap(chebyshev_values)(a)
    single = jnp.stack([chebyshev_values(r) for r in a])
    assert vm.shape == (4, 9)
    assert_array_roundoff(vm, single, n_ops=10, dtype="float64", label="cheb_vmap")
    jitted = jax.jit(chebyshev_coefficients)(a[1])
    assert_array_roundoff(jitted, chebyshev_coefficients(a[1]), n_ops=10, dtype="float64", label="cheb_jit")
    g = _grid(8)
    prob = ChebyshevDirichletProblem(grid=g, sigma=1.0)
    f = a[:, :9]
    sol = jax.vmap(lambda r: prob.solve(r, DenseLU(throw=True), (0.5, -1.0)))(f)
    assert sol.shape == (4, 9)
    assert prob.solve(f[0].astype(jnp.float32), DenseLU(throw=True)).dtype == jnp.float32
    j = jax.jit(lambda r: prob.solve(r, DenseLU(throw=True), (0.5, -1.0)))(f[0])
    assert_array_roundoff(j, sol[0], n_ops=40, dtype="float64", label="cheb_solve_jit_vmap")


def test_dirichlet_problem_boundary_and_shift():
    """Shifted problem u'' - u = 0 with u(0) = 1, u(1) = e has the solution e^x (boundary lifting)."""
    g = _grid(24, 0.0, 1.0)
    x = np.asarray(g.coordinates("node")[:, 0])
    prob = ChebyshevDirichletProblem(grid=g, sigma=1.0)
    got = prob.solve(jnp.zeros(25), DenseLU(throw=True), (1.0, math.e))
    assert float(got[0]) == 1.0
    assert float(got[-1]) == math.e
    assert_array_roundoff(got, np.exp(x), n_ops=10 * 25, dtype="float64", label="cheb_exp_bvp")
    op = prob.operator(jnp.float64)
    assert isinstance(op, lx.MatrixLinearOperator)
    assert op.as_matrix().shape == (23, 23)


def test_chebyshev_derivative_operator():
    """ChebyshevDerivative applies D^m along its axis to every component of a "node" Field (matches the matrix)."""
    g = ChebyshevGrid(shape=(6, 5), lower=(0.0, -1.0), upper=(2.0, 1.0))
    data = jnp.asarray(np.random.default_rng(4).standard_normal((7, 6, 2)))
    op = ChebyshevDerivative(grid=g, axis=1, derivative_order=2)
    assert isinstance(op, AbstractOperator)
    assert op.order is None
    assert op.stencil_width is None
    out = op(Field(data=data, domain=g, location="node", names=("u", "v")), 0.0, None)
    d = np.asarray(chebyshev_differentiation_matrix(g, axis=1, order=2))
    ref = np.einsum("ab,ibc->iac", d, np.asarray(data))
    assert out.names == ("d2u/dx12", "d2v/dx12")
    assert_array_roundoff(out.data, ref, n_ops=12, dtype="float64", label="cheb_operator")
    out1 = ChebyshevDerivative(grid=g, axis=0, derivative_order=1)(
        Field(data=data, domain=g, location="node", names=("u", "v")), 0.0, None
    )
    assert out1.names == ("du/dx0", "dv/dx0")
    assert out1.data.dtype == data.dtype


def test_check_grads():
    """Transforms, the operator and the Dirichlet solve (implicit, w.r.t. f) pass check_grads fwd and rev."""
    g = _grid(8)
    v = jnp.asarray(np.random.default_rng(5).standard_normal(9))
    op = ChebyshevDerivative(grid=g, axis=0, derivative_order=1)
    prob = ChebyshevDirichletProblem(grid=g, sigma=2.0)
    fns = [
        chebyshev_coefficients,
        chebyshev_values,
        lambda r: op(Field(data=r[:, None], domain=g, location="node", names=("u",)), 0.0, None).data,
        lambda r: prob.solve(r, DenseLU(throw=True), (1.0, 2.0)),
    ]
    for fn in fns:
        check_grads(jax.jit(fn), (v,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    prob = ChebyshevDirichletProblem(grid=_grid(8))

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(r):
        return chebyshev_values(chebyshev_coefficients(r)) + prob.solve(r, DenseLU(throw=True))

    for seed in range(3):
        run(jnp.asarray(np.random.default_rng(seed).standard_normal(9)))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: chebyshev_differentiation_matrix(_grid(4), order=0), "order"),
        (lambda: chebyshev_differentiation_matrix(_grid(4), order=5), "order"),
        (lambda: chebyshev_differentiation_matrix(_grid(4), axis=1), "axis"),
        (lambda: ChebyshevDirichletProblem(grid=ChebyshevGrid((4, 4), (0.0, 0.0), (1.0, 1.0))), "ndim"),
        (lambda: ChebyshevDirichletProblem(grid=_grid(4), sigma=-1.0), "sigma"),
        (lambda: ChebyshevDerivative(grid=_grid(4), axis=1, derivative_order=1), "axis"),
        (lambda: ChebyshevDerivative(grid=_grid(4), axis=0, derivative_order=5), "order"),
    ],
    ids=["order0", "order5", "axis", "ndim", "sigma", "op_axis", "op_order"],
)
def test_invalid_config_raises(call, match):
    """ValueError rules of section 2.2: order in 1..4, axis < ndim, 1D Dirichlet problem, sigma >= 0."""
    with pytest.raises(ValueError, match=match):
        call()


def test_operator_rejects_non_node_field():
    """ChebyshevDerivative needs "node" Fields (ValueError naming the location)."""
    g = _grid(4)
    op = ChebyshevDerivative(grid=g, axis=0, derivative_order=1)
    with pytest.raises(ValueError, match="location"):
        op(Field(data=jnp.zeros((4, 1)), domain=g, location="cell", names=("u",)), 0.0, None)

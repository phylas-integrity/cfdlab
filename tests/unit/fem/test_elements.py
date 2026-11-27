"""cfdlab.fem.elements: reference P1, P2 (triangle) and Q1, Q2 (quadrilateral) Lagrange elements (P07-C01)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.elements import LagrangeElement
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

ELEMENTS = [
    pytest.param("triangle", 1, id="P1"),
    pytest.param("triangle", 2, id="P2"),
    pytest.param("quadrilateral", 1, id="Q1"),
    pytest.param("quadrilateral", 2, id="Q2"),
]


def _points(cell, n=1000):
    """1000 reference points from default_rng(0): rejection into the triangle, uniform on [-1, 1]^2 for quads."""
    rng = np.random.default_rng(0)
    if cell == "triangle":
        out = np.empty((0, 2))
        while out.shape[0] < n:
            p = rng.uniform(0.0, 1.0, (2 * n, 2))
            out = np.concatenate([out, p[p.sum(axis=1) <= 1.0]])
        return jnp.asarray(out[:n])
    return jnp.asarray(rng.uniform(-1.0, 1.0, (n, 2)))


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_partition_of_unity(cell, p):
    """Lagrange bases reproduce constants: sum_a phi_a = 1 and sum_a grad phi_a = 0 (Hughes 2000, ch. 3)."""
    el = LagrangeElement(cell=cell, degree=p)
    xi = _points(cell)
    phi = np.asarray(el.basis(xi))
    dphi = np.asarray(el.grad_basis(xi))
    n_loc = el.n_local()
    assert_roundoff(
        float(np.max(np.abs(phi.sum(axis=1) - 1.0))),
        scale=float(np.max(np.abs(phi).sum(axis=1))),
        n_ops=n_loc + 4,
        dtype="float64",
        label=f"pou_{cell}{p}",
    )
    assert_roundoff(
        float(np.max(np.abs(dphi.sum(axis=1)))),
        scale=float(np.max(np.abs(dphi).sum(axis=1))),
        n_ops=n_loc + 4,
        dtype="float64",
        label=f"pou_grad_{cell}{p}",
    )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_kronecker(cell, p):
    """Nodal (Kronecker) property phi_a(node_b) = delta_ab, exactly in floating point at the reference nodes."""
    el = LagrangeElement(cell=cell, degree=p)
    phi = el.basis(el.nodes())
    assert phi.shape == (el.n_local(), el.n_local())
    assert jnp.array_equal(phi, jnp.eye(el.n_local()))


def test_hand_values():
    """Hand values: local dof order of section 2.2 and P1, P2, Q1, Q2 bases at hand-computable points."""
    p1, p2 = LagrangeElement("triangle", 1), LagrangeElement("triangle", 2)
    q1, q2 = LagrangeElement("quadrilateral", 1), LagrangeElement("quadrilateral", 2)
    assert [e.n_local() for e in (p1, p2, q1, q2)] == [3, 6, 4, 9]
    assert np.array_equal(np.asarray(p2.nodes()), [[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5]])
    want_q2 = [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0], [0, 0]]
    assert np.array_equal(np.asarray(q2.nodes()), want_q2)
    assert np.array_equal(np.asarray(q1.nodes()), want_q2[:4])
    assert np.array_equal(np.asarray(p1.nodes()), [[0, 0], [1, 0], [0, 1]])
    x = jnp.asarray([[0.25, 0.5]])
    assert_array_roundoff(p1.basis(x), [[0.25, 0.25, 0.5]], n_ops=3, dtype="float64", label="p1_hand")
    # lambda = (0.25, 0.25, 0.5): vertices l (2 l - 1) = -0.125, -0.125, 0; edges 4 l_i l_j = 0.25, 0.5, 0.5
    want = [[-0.125, -0.125, 0.0, 0.25, 0.5, 0.5]]
    assert_array_roundoff(p2.basis(x), want, n_ops=6, dtype="float64", label="p2_hand")
    assert_array_roundoff(
        p1.grad_basis(x), [[[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]], n_ops=2, dtype="float64", label="p1_grad"
    )
    y = jnp.asarray([[0.5, -0.5]])
    assert_array_roundoff(q1.basis(y), [[0.1875, 0.5625, 0.1875, 0.0625]], n_ops=4, dtype="float64", label="q1_hand")
    # 1D Q2 factors at 0.5: (x(x-1)/2, 1 - x^2, x(x+1)/2) = (-0.125, 0.75, 0.375); at -0.5: (0.375, 0.75, -0.125)
    lx, ly = {-1: -0.125, 0: 0.75, 1: 0.375}, {-1: 0.375, 0: 0.75, 1: -0.125}
    want_q = [[lx[int(a)] * ly[int(b)] for a, b in want_q2]]
    assert_array_roundoff(q2.basis(y), want_q, n_ops=8, dtype="float64", label="q2_hand")
    assert jnp.array_equal(p1.hessian_basis(x), jnp.zeros((1, 3, 2, 2)))
    # Q1 vertex 0: (1 - x)(1 - y)/4, d2/dxdy = 1/4, d2/dx2 = 0
    h = np.asarray(q1.hessian_basis(y))
    assert np.array_equal(h[0, 0], [[0.0, 0.25], [0.25, 0.0]])


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_grad_and_hessian_match_autodiff(cell, p):
    """Closed-form gradients and Hessians equal jax.jacfwd and jax.hessian of the closed-form basis."""
    el = LagrangeElement(cell=cell, degree=p)
    xi = _points(cell, 50)

    def one(z):
        return el.basis(z[None, :])[0]

    jac = jax.vmap(jax.jacfwd(one))(xi)
    hes = jax.vmap(jax.hessian(one))(xi)
    assert_array_roundoff(el.grad_basis(xi), jac, n_ops=16, dtype="float64", label=f"grad_ad_{cell}{p}")
    assert_array_roundoff(el.hessian_basis(xi), hes, n_ops=16, dtype="float64", label=f"hess_ad_{cell}{p}")


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_reproduces_complete_polynomials(cell, p):
    """Interpolation at the nodes reproduces P_p (triangles) or Q_p (quadrilaterals) exactly up to round-off."""
    el = LagrangeElement(cell=cell, degree=p)
    nodes = np.asarray(el.nodes())
    xi = _points(cell, 200)
    pts = np.asarray(xi)
    exps = [(a, b) for a in range(p + 1) for b in range(p + 1) if cell == "quadrilateral" or a + b <= p]
    phi = np.asarray(el.basis(xi))
    for a, b in exps:
        coef = nodes[:, 0] ** a * nodes[:, 1] ** b
        val = phi @ coef
        want = pts[:, 0] ** a * pts[:, 1] ** b
        scale = float(np.max(np.abs(phi) @ np.abs(coef)))
        err = float(np.max(np.abs(val - want)))
        assert_roundoff(err, scale=scale, n_ops=2 * el.n_local() + 4, dtype="float64", label=f"repro_{cell}{p}_{a}{b}")


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_shapes_dtype_jit_vmap(cell, p):
    """Shape contract (q, n_loc), (q, n_loc, 2), (q, n_loc, 2, 2); float32 stays float32; jit == eager; vmap."""
    el = LagrangeElement(cell=cell, degree=p)
    xi = _points(cell, 7)
    n = el.n_local()
    assert el.basis(xi).shape == (7, n)
    assert el.grad_basis(xi).shape == (7, n, 2)
    assert el.hessian_basis(xi).shape == (7, n, 2, 2)
    assert el.nodes().shape == (n, 2)
    for f in (el.basis, el.grad_basis, el.hessian_basis):
        assert f(xi).dtype == jnp.float64
        assert f(xi.astype(jnp.float32)).dtype == jnp.float32
        assert_array_roundoff(jax.jit(f)(xi), f(xi), n_ops=16, dtype="float64", label=f"jit_{cell}{p}")
    batch = jnp.stack([xi, 0.5 * xi, 0.25 * xi])
    vm = jax.vmap(el.basis)(batch)
    assert vm.shape == (3, 7, n)
    assert_array_roundoff(vm, jnp.stack([el.basis(b) for b in batch]), n_ops=16, dtype="float64", label="el_vmap")


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_check_grads(cell, p):
    """Basis and gradient are polynomials in xi: check_grads forward and reverse to order 2 (float64)."""
    el = LagrangeElement(cell=cell, degree=p)
    xi = _points(cell, 5)
    check_grads(jax.jit(el.basis), (xi,), order=2, modes=["fwd", "rev"])
    check_grads(jax.jit(el.grad_basis), (xi,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted basis evaluations with equal shapes trace once (eqx.debug.assert_max_traces)."""
    el = LagrangeElement("triangle", 2)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(z):
        return el.grad_basis(z)

    for seed in range(3):
        run(jnp.asarray(np.random.default_rng(seed).uniform(0.0, 0.5, (4, 2))))


@pytest.mark.parametrize("degree", [0, 3, -1])
def test_invalid_config_raises(degree):
    """ValueError rule of section 2.2: LagrangeElement degree must be 1 or 2."""
    with pytest.raises(ValueError, match="degree"):
        LagrangeElement("triangle", degree)

"""P07-C04: SUPG consistency and oscillation-free boundary layers (contract section 8).

Brooks and Hughes 1982 (SUPG is consistent: the residual of an exact solution in V_h vanishes for every kappa);
Christie, Griffiths, Mitchell and Zienkiewicz 1976 (with the optimal tau the P1 scheme of a problem reducible to
1D is nodally exact, hence free of oscillations at any cell Peclet number); Tezduyar and Park 1986 (element
length). Plain Galerkin oscillates on the same boundary layer (negative control).
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps

from cfdlab.fem.forms import LoadForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.supg import AdvectionDiffusionSUPG, _laplacians, _tau
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import ToleranceError, assert_positive, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.verification


def _beta(x):
    return jnp.stack([1.0 + 0.3 * x[..., 1], -0.5 + 0.2 * x[..., 0]], axis=-1)


def _patch_params(p, kappa):
    """Patch fields in V_h (linear for P1, quadratic for P2) and f = -kappa Lap u + beta . grad u."""
    q = 1.0 if p == 2 else 0.0

    def u(x):
        lin = 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]
        return lin + q * (0.8 * x[..., 0] ** 2 - 1.1 * x[..., 0] * x[..., 1] + 0.6 * x[..., 1] ** 2)

    def f(x):
        gx = 1.7 + q * (1.6 * x[..., 0] - 1.1 * x[..., 1])
        gy = -0.9 + q * (-1.1 * x[..., 0] + 1.2 * x[..., 1])
        b = _beta(x)
        return -kappa * 2.8 * q + b[..., 0] * gx + b[..., 1] * gy

    return {"beta": _beta, "f": f, "g": u}


def _matrix(prob, params):
    """Assembled full matrix (float64 SciPy CSR, forward only) from the problem's element matrices."""
    em = np.asarray(eqx.filter_jit(lambda pr: pr._form().element_matrices(params))(prob))
    cells = np.asarray(prob.space.cells)
    m, n = cells.shape[1], prob.space.dofmap.n_dofs
    rows = np.repeat(cells[:, :, None], m, axis=2).reshape(-1)
    cols = np.repeat(cells[:, None, :], m, axis=1).reshape(-1)
    a = sps.csr_matrix(sps.coo_matrix((em.reshape(-1), (rows, cols)), shape=(n, n)))
    a.eliminate_zeros()
    return a


def _without_supg_load(prob, u, params):
    """Negative control (P1): the residual with the plain load (f, v), the SUPG term tau (beta . grad v, f) dropped."""
    return prob._form().apply(u, params) - LoadForm(prob.space)(params)


def _without_laplacian(prob, u, params):
    """Negative control (P2): the residual with -kappa Lap u_h dropped from the stabilization's strong residual."""
    space = prob.space
    geo = space.geometry()
    bg = jnp.einsum("cqd,cqad->cqa", jnp.asarray(params["beta"](geo.x)), geo.grads)
    lap = jnp.einsum("cqb,cb->cq", _laplacians(space), u[space.cells])
    te = jnp.einsum("c,cq,cqa,cq->ca", _tau(space, prob.kappa, params), geo.weights, bg, lap)
    t = jnp.zeros(space.dofmap.n_dofs, dtype=te.dtype).at[space.cells.reshape(-1)].add(te.reshape(-1))
    return prob.residual(u, params) + prob.kappa * t


_CONTROLS = {1: _without_supg_load, 2: _without_laplacian}


@pytest.mark.parametrize("kappa", [1e-1, 1e-3, 1e-6])
@pytest.mark.parametrize("p", [1, 2])
def test_supg_consistency(p, kappa):
    """Brooks and Hughes 1982 consistency: the interpolant of a V_h solution has zero residual at the free dofs.

    Unstructured 200 cells, beta = (1 + 0.3 y, -0.5 + 0.2 x); scale max_F (|A||u| + |b|), n_ops = 2 max_row_nnz.
    The inconsistent controls (P1 without the SUPG load term, P2 without -kappa Lap u_h) must fail.
    """
    prob = AdvectionDiffusionSUPG(FunctionSpace(red_refine(delaunay_box_mesh(6, 14, 3)), p), kappa)
    params = _patch_params(p, kappa)
    u = prob.space.interpolate(params["g"])
    free = np.asarray(prob._constraint.free())
    a = _matrix(prob, params)
    b = -np.asarray(prob.residual(jnp.zeros_like(u), params))
    scale = float(np.max((abs(a) @ np.abs(np.asarray(u)) + np.abs(b))[free]))
    nnz = int(np.max(np.diff(a.indptr)))
    label = f"supg.consistency.P{p}.kappa{kappa:g}"
    r = np.asarray(prob.residual(u, params))[free]
    assert_roundoff(float(np.max(np.abs(r))), scale=scale, n_ops=2 * nnz, dtype="float64", label=label)
    bad = np.asarray(_CONTROLS[p](prob, u, params))[free]
    with pytest.raises(ToleranceError):
        assert_roundoff(float(np.max(np.abs(bad))), scale=scale, n_ops=2 * nnz, dtype="float64", label=f"{label}.ctrl")


def _layer_params(kappa):
    """Return beta = (1, 0), f = 1, g the 1D layer u = x - (e^{(x-1)/kappa} - e^{-1/kappa}) / (1 - e^{-1/kappa}).

    Every exponent is <= 0 (no overflow for any kappa); the denominator is -expm1(-1/kappa).
    """

    def u(x):
        num = jnp.exp((x[..., 0] - 1.0) / kappa) - jnp.exp(-1.0 / kappa)
        return x[..., 0] - num / -jnp.expm1(-1.0 / kappa)

    return {
        "beta": lambda x: jnp.stack([1.0 + 0.0 * x[..., 0], 0.0 * x[..., 0]], axis=-1),
        "f": lambda x: 1.0 + 0.0 * x[..., 0],
        "g": u,
    }


def _layer_solve(n, kappa, stabilized):
    mesh = structured_simplex_mesh((n, 4), (0.0, 0.0), (1.0, 0.25))
    prob = AdvectionDiffusionSUPG(FunctionSpace(mesh, 1), kappa, stabilized=stabilized)
    params = _layer_params(kappa)
    uh = np.asarray(eqx.filter_jit(lambda pr: pr.solve(params, pr.sparse_direct(params)))(prob))
    return prob, params, uh


_KAPPAS = [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]


@pytest.mark.parametrize("kappa", _KAPPAS)
@pytest.mark.parametrize("n", [16, 32])
def test_supg_oscillation_free(n, kappa):
    """Christie, Griffiths, Mitchell and Zienkiewicz 1976: optimal-tau P1 SUPG is nodally exact on the 1D layer.

    Cell Peclet 1.6 to 3.1e6. Forward error against ||A_FF^-1||_inf max_F (|A||u| + |b - A_FC g|) (section 2.2,
    A_FF materialized in float64 NumPy), n_ops = 2 max_row_nnz = 14; and min u_h >= 0 up to round-off.
    """
    prob, params, uh = _layer_solve(n, kappa, True)
    u = np.asarray(prob.space.interpolate(params["g"]))
    a = _matrix(prob, params).toarray()
    free, bnd = np.asarray(prob._constraint.free()), np.asarray(prob._constraint.dofs)
    nnz = int(np.max(np.count_nonzero(a, axis=1)))
    assert 2 * nnz == 14
    b = -np.asarray(prob.residual(jnp.zeros(u.shape), params))[free] - a[np.ix_(free, bnd)] @ u[bnd]
    aff = a[np.ix_(free, free)]
    inv_norm = float(np.max(np.sum(np.abs(np.linalg.inv(aff)), axis=1)))
    scale = inv_norm * float(np.max(np.abs(aff) @ np.abs(u[free]) + np.abs(b)))
    label = f"supg.layer.n{n}.kappa{kappa:g}"
    assert_roundoff(float(np.max(np.abs(uh - u))), scale=scale, n_ops=14, dtype="float64", label=label)
    assert_positive([float(np.min(uh)) + roundoff_atol(14, 1.0, "float64")], scale=1.0, label=f"{label}.min")


@pytest.mark.parametrize("kappa", [1e-3, 1e-4, 1e-6, 1e-8])
@pytest.mark.parametrize("n", [16, 32])
def test_galerkin_oscillates(n, kappa):
    """Negative control (Brooks and Hughes 1982): plain Galerkin undershoots, min u_h < -0.4 for kappa <= 1e-3.

    The positivity assertion of the SUPG test must fail (pytest.raises(ToleranceError)).
    """
    _, _, uh = _layer_solve(n, kappa, False)
    label = f"supg.galerkin.n{n}.kappa{kappa:g}"
    assert_positive([-0.4 - float(np.min(uh))], scale=1.0, label=f"{label}.undershoot")
    with pytest.raises(ToleranceError):
        assert_positive([float(np.min(uh)) + roundoff_atol(14, 1.0, "float64")], scale=1.0, label=f"{label}.min")

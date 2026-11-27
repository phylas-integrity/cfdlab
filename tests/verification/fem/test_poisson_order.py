"""P07-C03: Poisson convergence orders of Lagrange P1 / P2 / Q1 / Q2 (contract section 8).

Manufactured solution (Roache 2002) ``u = sin(1.3 pi x + 0.4) cos(0.9 pi y - 0.3) + x^2 y`` (no symmetry,
non-homogeneous Dirichlet data), ``f = -Lap u`` by ``cfdlab.verification.mms.manufactured_source``, ``kappa = 1``.
A priori estimate (Brenner and Scott 2008, ch. 5): ``||u - u_h||_L2 = O(h^{p+1})``, ``|u - u_h|_H1 = O(h^p)``;
the same with the symmetric Nitsche condition (Nitsche 1971, ``gamma = 10``). Strong Dirichlet by nodal
interpolation at the boundary dofs, ``SparseDirect``, error norms with ``n = p + 3`` quadrature. ``h = 1/N`` on
structured meshes and the maximum edge length on the unstructured family ``delaunay_box_mesh(6, 14, 3)`` and its
red refinements.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps
import sympy as sp

from cfdlab.fem.poisson import PoissonProblem
from cfdlab.fem.space import FunctionSpace
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.verification.mms import lambdify_jax, manufactured_source

pytestmark = pytest.mark.verification

X, Y = sp.symbols("x y")
_U = sp.sin(1.3 * sp.pi * X + 0.4) * sp.cos(0.9 * sp.pi * Y - 0.3) + X**2 * Y
_SYM = (X, Y)
_EXACT = lambdify_jax(_U, _SYM)
_GRAD = [lambdify_jax(sp.diff(_U, v), _SYM) for v in _SYM]
_PARAMS = {"f": manufactured_source(_U, lambda u: -(sp.diff(u, X, 2) + sp.diff(u, Y, 2)), _SYM), "g": _EXACT}


def _grad_exact(x):
    return jnp.stack([g(x) for g in _GRAD], axis=-1)


def _distort(mesh):
    """``(x + 0.05 sin(pi x) sin(2 pi y), y + 0.05 sin(2 pi x) sin(pi y))``; the boundary is mapped onto itself."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    nodes = jnp.stack(
        [
            x + 0.05 * jnp.sin(jnp.pi * x) * jnp.sin(2 * jnp.pi * y),
            y + 0.05 * jnp.sin(2 * jnp.pi * x) * jnp.sin(jnp.pi * y),
        ],
        axis=-1,
    )
    return eqx.tree_at(lambda m: m.nodes, mesh, nodes)


def _max_edge(mesh):
    """Maximum edge length (the unstructured ``h``)."""
    xv = np.asarray(mesh.nodes)[np.asarray(mesh.cells)]
    return float(np.max(np.linalg.norm(xv - np.roll(xv, -1, axis=1), axis=-1)))


def _meshes(family, levels):
    """``(h, mesh)`` per level: structured N (triangles, quadrilaterals, distorted) or unstructured refinements."""
    if family == "unstructured":
        mesh = delaunay_box_mesh(6, 14, 3)
        out = []
        for _ in range(levels):
            out.append((_max_edge(mesh), mesh))
            mesh = red_refine(mesh)
        return out
    make = structured_simplex_mesh if family == "triangle" else structured_quad_mesh
    out = []
    for n in levels:
        mesh = make((n, n), (0.0, 0.0), (1.0, 1.0))
        out.append((1.0 / n, _distort(mesh) if family == "distorted" else mesh))
    return out


@eqx.filter_jit
def _solve_and_measure(prob):
    u = prob.solve(_PARAMS, prob.sparse_direct(_PARAMS))
    return prob.space.error_norms(u, _EXACT, _grad_exact)


@eqx.filter_jit
def _norms_of_exact(space):
    return space.error_norms(jnp.zeros(space.dofmap.n_dofs), _EXACT, _grad_exact)


def _run(family, p, levels, boundary):
    """Errors per level, the reference norms ``(||u||_L2, |u|_H1)`` on the finest mesh and the finest max_row_nnz."""
    hs, l2, h1, probs = [], [], [], []
    for h, mesh in _meshes(family, levels):
        probs.append(PoissonProblem(FunctionSpace(mesh, p), boundary=boundary, gamma=10.0))
        e0, e1 = _solve_and_measure(probs[-1])
        hs.append(h)
        l2.append(float(e0))
        h1.append(float(e1))
    ref_l2, ref_h1 = (float(v) for v in _norms_of_exact(probs[-1].space))
    nnz = int(np.max(np.diff(np.asarray(probs[-1]._pattern.indptr))))
    return hs, l2, h1, ref_l2, ref_h1, nnz


def _assert_orders(label, p, run):
    hs, l2, h1, ref_l2, ref_h1, nnz = run
    assert_convergence_order(
        hs, l2, expected=float(p + 1), reference_abs=ref_l2, label=f"{label}.L2", dtype="float64", n_ops_hint=2 * nnz
    )
    assert_convergence_order(
        hs, h1, expected=float(p), reference_abs=ref_h1, label=f"{label}.H1", dtype="float64", n_ops_hint=2 * nnz
    )


_STRUCT_P1 = [8, 16, 32, 64, 128]
_STRUCT_P2 = [4, 8, 16, 32, 64]
_SLOW = pytest.mark.slow


@pytest.mark.parametrize(
    ("family", "p", "levels"),
    [
        ("triangle", 1, _STRUCT_P1),
        ("triangle", 2, _STRUCT_P2),
        ("unstructured", 1, 5),
        ("unstructured", 2, 4),
        pytest.param("quadrilateral", 1, _STRUCT_P1, marks=_SLOW),
        pytest.param("quadrilateral", 2, _STRUCT_P2, marks=_SLOW),
        pytest.param("distorted", 1, _STRUCT_P1, marks=_SLOW),
        pytest.param("distorted", 2, _STRUCT_P2, marks=_SLOW),
    ],
    ids=[
        "P1-structured",
        "P2-structured",
        "P1-unstructured",
        "P2-unstructured",
        "Q1",
        "Q2",
        "Q1-distorted",
        "Q2-distorted",
    ],
)
def test_poisson_order(family, p, levels):
    """A priori estimate (Brenner and Scott 2008, ch. 5): L2 order p + 1 and H1 order p, strong Dirichlet."""
    _assert_orders(f"poisson.order.{family}.P{p}", p, _run(family, p, levels, "dirichlet"))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("family", "p", "levels"),
    [
        ("triangle", 1, [8, 16, 32, 64]),
        ("triangle", 2, [4, 8, 16, 32]),
        ("unstructured", 1, 4),
        ("unstructured", 2, 4),
    ],
    ids=["P1-structured", "P2-structured", "P1-unstructured", "P2-unstructured"],
)
def test_nitsche_order(family, p, levels):
    """Nitsche 1971 (symmetric, gamma = 10, h_e the facet length): L2 order p + 1 and H1 order p."""
    _assert_orders(f"poisson.nitsche_order.{family}.P{p}", p, _run(family, p, levels, "nitsche"))


def _patch_params(p):
    """Patch-test fields in V_h: linear (P1) or the quadratic field (P2); f = -Lap u = 0 or -2.8."""

    def u(x):
        lin = 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]
        quad = 0.8 * x[..., 0] ** 2 - 1.1 * x[..., 0] * x[..., 1] + 0.6 * x[..., 1] ** 2
        return lin + (quad if p == 2 else 0.0)

    f = -2.8 if p == 2 else 0.0
    return {"f": lambda x: f + 0.0 * x[..., 0], "g": u}


@pytest.mark.slow
@pytest.mark.parametrize("p", [1, 2])
def test_nitsche_consistency(p):
    """Nitsche 1971 consistency: the residual of the interpolant of a V_h solution vanishes to round-off.

    Unstructured 200 cells; scale max_i (|A + N||u| + |b|)_i, n_ops = 2 max_row_nnz.
    """
    space = FunctionSpace(red_refine(delaunay_box_mesh(6, 14, 3)), p)
    prob = PoissonProblem(space, boundary="nitsche", gamma=10.0)
    params = _patch_params(p)
    u = np.asarray(space.interpolate(params["g"]))
    r = np.asarray(prob.residual(jnp.asarray(u), params))
    b = -np.asarray(prob.residual(jnp.zeros(u.shape), params))
    em = np.asarray(eqx.filter_jit(lambda pr: pr._element_matrices(params))(prob))
    cells = np.asarray(space.cells)
    m = cells.shape[1]
    rows = np.repeat(cells[:, :, None], m, axis=2).reshape(-1)
    cols = np.repeat(cells[:, None, :], m, axis=1).reshape(-1)
    n = space.dofmap.n_dofs
    a = sps.csr_matrix(sps.coo_matrix((em.reshape(-1), (rows, cols)), shape=(n, n)))
    a.eliminate_zeros()
    nnz = int(np.max(np.diff(a.indptr)))
    scale = float(np.max(abs(a) @ np.abs(u) + np.abs(b)))
    assert_roundoff(
        float(np.max(np.abs(r))), scale=scale, n_ops=2 * nnz, dtype="float64", label=f"poisson.nitsche_consistency.P{p}"
    )

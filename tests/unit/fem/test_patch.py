"""Irons patch test for cfdlab.fem.poisson on distorted 3 x 3 patches (contract P07-C01).

Taylor, Simo, Zienkiewicz and Chan 1986: a conforming, consistent element reproduces every field of the
completeness degree exactly on an arbitrary patch. The unit-square patch (Phase 01 ``structured_simplex_mesh`` /
``structured_quad_mesh``, 3 x 3 cells) has its four interior vertices moved; Poisson with Dirichlet data of the
exact field on the patch boundary is solved with Phase 02 ``DenseLU`` and compared at every dof.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps

from cfdlab.fem.poisson import PoissonProblem
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

_MOVED = np.array([5, 6, 9, 10])
_SHIFT = np.array([[0.08, -0.05], [-0.06, 0.07], [0.05, 0.09], [-0.07, -0.04]])


def _patch_space(cell, p):
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    mesh = make((3, 3), (0.0, 0.0), (1.0, 1.0))
    nodes = np.array(mesh.nodes, dtype=np.float64)
    nodes[_MOVED] += _SHIFT
    mesh = eqx.tree_at(lambda m: m.nodes, mesh, jnp.asarray(nodes))
    return FunctionSpace(mesh, p)


def _field(kind):
    if kind == "linear":
        return (lambda x: 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1]), 0.0

    def u(x):
        quad = 0.8 * x[..., 0] ** 2 - 1.1 * x[..., 0] * x[..., 1] + 0.6 * x[..., 1] ** 2
        return 0.3 + 1.7 * x[..., 0] - 0.9 * x[..., 1] + quad

    return u, -2.8


@pytest.mark.parametrize(
    ("cell", "p", "kind"),
    [
        ("triangle", 1, "linear"),
        ("triangle", 2, "linear"),
        ("triangle", 2, "quadratic"),
        ("quadrilateral", 1, "linear"),
        ("quadrilateral", 2, "linear"),
    ],
    ids=["P1-linear", "P2-linear", "P2-quadratic", "Q1-linear", "Q2-linear"],
)
def test_patch_test(cell, p, kind):
    """Irons patch test (Taylor, Simo, Zienkiewicz and Chan 1986): u_h equals the exact field at every dof.

    Interior vertices 5, 6, 9, 10 moved by (0.08, -0.05), (-0.06, 0.07), (0.05, 0.09), (-0.07, -0.04); linear
    field with f = 0, quadratic field with f = -Lap u = -2.8 (P2). assert_roundoff(max |u_h - u|, scale =
    ||A_FF^-1||_inf max_F (|A||u| + |b|), n_ops = 2 max_row_nnz) (section 2.2). Q2 with the bilinear map is not
    claimed to pass a quadratic patch on distorted quadrilaterals.
    """
    space = _patch_space(cell, p)
    u_fn, lap = _field(kind)
    params = {"f": lambda x: lap + 0.0 * x[..., 0], "g": u_fn}
    prob = PoissonProblem(space)
    u_h = np.asarray(prob.solve(params, DenseLU(throw=True)))
    exact = np.asarray(space.interpolate(u_fn))
    em = np.asarray(prob._element_matrices(params))
    cells = np.asarray(space.cells)
    n = space.dofmap.n_dofs
    rows = np.repeat(cells[:, :, None], cells.shape[1], axis=2).reshape(-1)
    cols = np.repeat(cells[:, None, :], cells.shape[1], axis=1).reshape(-1)
    a = sps.coo_matrix((em.reshape(-1), (rows, cols)), shape=(n, n)).toarray()
    free = np.asarray(prob._constraint.free())
    bnd = np.asarray(prob._constraint.dofs)
    r0 = np.asarray(prob.residual(jnp.zeros(n), params))
    b = -r0[free] - a[np.ix_(free, bnd)] @ exact[bnd]
    aff = a[np.ix_(free, free)]
    terms = np.abs(aff) @ np.abs(exact[free]) + np.abs(b)
    scale = float(np.max(np.sum(np.abs(np.linalg.inv(aff)), axis=1)) * np.max(terms))
    nnz = int(np.max(np.count_nonzero(a, axis=1)))
    assert np.array_equal(np.asarray(space.coordinates("dof"))[_MOVED], np.asarray(space.mesh.nodes)[_MOVED])
    assert_roundoff(
        float(np.max(np.abs(u_h - exact))),
        scale=scale,
        n_ops=2 * nnz,
        dtype="float64",
        label=f"poisson.patch.{cell}.P{p}.{kind}",
    )

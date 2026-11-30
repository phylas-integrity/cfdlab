"""Unit tests of cfdlab.fsi.mesh_motion (contract docs/design/phase-7F.md revision 2, section 3.6).

``HarmonicExtension`` solves ``-div grad u = 0`` per displacement component with Dirichlet data on the given
boundary dofs (Q1 Galerkin, Phase 07 ``DiffusionForm`` and ``DirichletConstraint``). Checked: the Q1 nine-point
stencil value by hand, exact reproduction of bilinear (harmonic, in-space) data (Galerkin orthogonality, Brenner
and Scott 2008, doi:10.1007/978-0-387-75934-0), discrete harmonicity of the free rows, linearity in the data, and
the D4 checklist (shape and dtype incl. vmap, jit equals eager, ValueError rules, int config, check_grads, no
retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.forms import DiffusionForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.mesh_motion import HarmonicExtension
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.krylov import CG
from cfdlab.meshes.quad import QuadMesh, structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit


def _space(shape=(2, 2), upper=(1.0, 1.0), dtype=jnp.float64):
    mesh = structured_quad_mesh(shape, (0.0, 0.0), upper)
    if dtype != mesh.nodes.dtype:
        mesh = QuadMesh(mesh.nodes.astype(dtype), mesh.cells)
    return FunctionSpace(mesh, 1)


def _extension(shape=(2, 2), upper=(1.0, 1.0), solver=None, dtype=jnp.float64):
    space = _space(shape, upper, dtype)
    return HarmonicExtension(space, space.dofmap.boundary_dofs, DenseLU(throw=True) if solver is None else solver)


def _bilinear(x):
    """Two bilinear (hence harmonic and Q1) fields of the reference coordinates."""
    u = 0.25 + 0.5 * x[:, 0] - 0.75 * x[:, 1] + 0.125 * x[:, 0] * x[:, 1]
    v = -0.5 + 0.375 * x[:, 0] + 0.25 * x[:, 1] - 0.625 * x[:, 0] * x[:, 1]
    return jnp.stack([u, v], axis=1)


def _random_data(ext, seed, dtype=jnp.float64):
    nb = int(ext.boundary_dofs.shape[0])
    return jax.random.normal(jax.random.key(seed), (nb, 2), dtype)


def _lu_ops(ext):
    """Operation count of one component: dense LU of the free block (3 nf) plus one element apply (9 per row)."""
    nf = ext.space.dofmap.n_dofs - int(ext.boundary_dofs.shape[0])
    return 3 * nf + 9 * 4


@pytest.mark.parametrize("solver", ["dense_lu", "cg"])
def test_hand_value_center_is_boundary_mean(solver):
    """Q1 stiffness on unit squares is the nine-point stencil (8/3 centre, -1/3 neighbours).

    On the 2 x 2 mesh the single interior node therefore takes the mean of its 8 boundary neighbours:
    data ``(k, -k / 2)`` at boundary node number ``k`` gives centre ``(sum k / 8, -sum k / 16)``. CG converges in
    one step on the single free dof.
    """
    lin = DenseLU(throw=True) if solver == "dense_lu" else CG()
    ext = _extension(solver=lin)
    k = jnp.arange(8, dtype=jnp.float64) + 1.0
    data = jnp.stack([k, -0.5 * k], axis=1)
    u = ext(data)
    assert u.shape == (9, 2)
    assert np.array_equal(np.asarray(u[ext.boundary_dofs]), np.asarray(data))
    expect = np.asarray([36.0 / 8.0, -36.0 / 16.0])
    assert_array_roundoff(u[4], expect, n_ops=_lu_ops(ext), dtype="float64", label=f"mesh_motion.hand[{solver}]")


def test_boundary_data_imposed_exactly():
    """Strong Dirichlet elimination: the boundary dofs carry the given data bit for bit."""
    ext = _extension((5, 4), (2.0, 1.0))
    data = _random_data(ext, 0)
    u = ext(data)
    assert np.array_equal(np.asarray(u[ext.boundary_dofs]), np.asarray(data))


def test_reproduces_bilinear_data():
    """Galerkin orthogonality: bilinear data is harmonic and lies in Q1, so the extension is exact everywhere."""
    ext = _extension((5, 4), (2.0, 1.0))
    exact = _bilinear(ext.space.nodes)
    u = ext(exact[ext.boundary_dofs])
    assert_array_roundoff(u, exact, n_ops=_lu_ops(ext), dtype="float64", label="mesh_motion.bilinear")


def test_free_rows_discretely_harmonic():
    """Discrete law of section 3.6: ``(K u_d)_F = 0`` at every free dof, per component.

    Scale: the summed magnitudes ``(|K| |u_d|)_F`` of the terms that cancel in each row.
    """
    ext = _extension((5, 4), (2.0, 1.0))
    u = ext(_random_data(ext, 1))
    form = DiffusionForm(ext.space)
    free = np.setdiff1d(np.arange(ext.space.dofmap.n_dofs), np.asarray(ext.boundary_dofs))
    em = np.asarray(form.element_matrices(None))
    cells = np.asarray(ext.space.cells)
    for d in range(2):
        r = np.asarray(form.apply(u[:, d], None))[free]
        mag = np.zeros(ext.space.dofmap.n_dofs)
        np.add.at(mag, cells, np.einsum("cij,cj->ci", np.abs(em), np.abs(np.asarray(u[:, d]))[cells]))
        assert_roundoff(
            float(np.max(np.abs(r))),
            scale=float(np.max(mag[free])),
            n_ops=_lu_ops(ext),
            dtype="float64",
            label=f"mesh_motion.harmonic[{d}]",
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_linear_in_boundary_data(seed):
    """Linearity: ``E(a g1 + b g2) = a E(g1) + b E(g2)`` to round-off (scale: the summed magnitudes)."""
    ext = _extension((5, 4), (2.0, 1.0))
    g1, g2 = _random_data(ext, 10 + seed), _random_data(ext, 20 + seed)
    a, b = 0.75, -1.5
    lhs = ext(a * g1 + b * g2)
    e1, e2 = ext(g1), ext(g2)
    rhs = a * e1 + b * e2
    assert_roundoff(
        float(jnp.max(jnp.abs(lhs - rhs))),
        scale=float(jnp.max(jnp.abs(a * e1) + jnp.abs(b * e2))),
        n_ops=3 * _lu_ops(ext),
        dtype="float64",
        label=f"mesh_motion.linearity[{seed}]",
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_dtype_preserved_and_jit_matches_eager(dtype):
    """D4: the output keeps the dtype of the data (float32 stays float32) and ``filter_jit`` equals eager."""
    ext = _extension((3, 3), dtype=dtype)
    data = _random_data(ext, 3, dtype)
    eager = ext(data)
    jitted = eqx.filter_jit(lambda e, g: e(g))(ext, data)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == (16, 2)
    assert_array_roundoff(jitted, eager, n_ops=_lu_ops(ext), dtype=np.dtype(dtype).name, label="mesh_motion.jit")


def test_vmap_over_boundary_data():
    """D4: ``vmap`` over a batch of boundary data equals the per-sample calls (round-off)."""
    ext = _extension((3, 3))
    batch = jnp.stack([_random_data(ext, s) for s in range(3)])
    out = jax.vmap(ext)(batch)
    assert out.shape == (3, 16, 2)
    for s in range(3):
        ref = ext(batch[s])
        assert_array_roundoff(out[s], ref, n_ops=_lu_ops(ext), dtype="float64", label=f"mesh_motion.vmap[{s}]")


def test_check_grads():
    """D4: the extension is linear in the data; forward and reverse derivatives agree with finite differences."""
    ext = _extension((3, 3))
    check_grads(ext, (_random_data(ext, 4),), order=1, modes=("fwd", "rev"))


def test_no_retracing():
    """D4: repeated calls with the same shapes compile once."""
    ext = _extension((3, 3))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(e, g):
        return e(g)

    for s in range(3):
        run(ext, _random_data(ext, s))


def test_int_config_accepted():
    """Section 2.1: integer index arrays of either width configure the same extension."""
    space = _space((3, 3))
    data = _random_data(_extension((3, 3)), 5)
    u64 = HarmonicExtension(space, space.dofmap.boundary_dofs.astype(jnp.int64), DenseLU(throw=True))(data)
    u32 = HarmonicExtension(space, space.dofmap.boundary_dofs.astype(jnp.int32), DenseLU(throw=True))(data)
    assert np.array_equal(np.asarray(u64), np.asarray(u32))


def _bad(rule):
    space = _space((2, 2))
    bnd = space.dofmap.boundary_dofs
    lu = DenseLU(throw=True)
    if rule == "components":
        mesh = structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0))
        HarmonicExtension(FunctionSpace(mesh, 1, components=2), bnd, lu)
    elif rule == "degree":
        HarmonicExtension(FunctionSpace(structured_quad_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 2), bnd, lu)
    elif rule == "simplex":
        tri = FunctionSpace(structured_simplex_mesh((2, 2), (0.0, 0.0), (1.0, 1.0)), 1)
        HarmonicExtension(tri, tri.dofmap.boundary_dofs, lu)
    elif rule == "empty":
        HarmonicExtension(space, jnp.zeros((0,), dtype=bnd.dtype), lu)
    elif rule == "out_of_range":
        HarmonicExtension(space, jnp.asarray([0, 9], dtype=bnd.dtype), lu)
    elif rule == "duplicate":
        HarmonicExtension(space, jnp.asarray([0, 0], dtype=bnd.dtype), lu)
    else:
        HarmonicExtension(space, bnd, lu)(jnp.zeros((int(bnd.shape[0]) + 1, 2)))


_MATCH = {
    "components": "scalar space",
    "degree": "Q1 space",
    "simplex": "QuadMesh",
    "empty": "empty",
    "out_of_range": "out of range",
    "duplicate": "duplicate",
    "data_shape": "boundary_displacement shape",
}


@pytest.mark.parametrize("rule", list(_MATCH))
def test_invalid_config_raises(rule):
    """Section 2.1 ValueError policy: one case per value-range rule."""
    with pytest.raises(ValueError, match=_MATCH[rule]):
        _bad(rule)

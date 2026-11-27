"""Unit tests for cfdlab.fem.forms: matrix-free forms and their assembly (P07-C02 gate file, contract section 3.5).

The gate tests (mass sums to area, stiffness rows sum to zero, symmetry, positive semidefiniteness, matrix-free
equals assembled, element matrices are the Jacobian) follow contract section 8, P07-C02; the remaining tests are
the D4 unit checklist for the public forms (hand values, dtypes, jit, vmap, check_grads, retrace, ValueError).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.forms import DiffusionForm, DivergenceForm, LoadForm, MassForm, ViscousForm
from cfdlab.fem.space import FunctionSpace
from cfdlab.linalg.sparse import bcoo_operator
from cfdlab.linalg.sparse_direct import SparsePattern
from cfdlab.meshes.quad import QuadMesh, structured_quad_mesh
from cfdlab.meshes.refine import delaunay_box_mesh, red_refine
from cfdlab.meshes.simplex import SimplexMesh, structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.unit

# (element id, cell, degree, mesh id, exact area) for the P07-C02 meshes.
CASES = [
    pytest.param("triangle", 1, "box", 3.0, id="P1-box"),
    pytest.param("triangle", 1, "unstructured", 1.0, id="P1-unstructured"),
    pytest.param("triangle", 2, "box", 3.0, id="P2-box"),
    pytest.param("triangle", 2, "unstructured", 1.0, id="P2-unstructured"),
    pytest.param("quadrilateral", 1, "box", 3.0, id="Q1-box"),
    pytest.param("quadrilateral", 1, "warped", 1.0, id="Q1-warped"),
    pytest.param("quadrilateral", 2, "box", 3.0, id="Q2-box"),
    pytest.param("quadrilateral", 2, "warped", 1.0, id="Q2-warped"),
]
ELEMENTS = [
    pytest.param("triangle", 1, id="P1"),
    pytest.param("triangle", 2, id="P2"),
    pytest.param("quadrilateral", 1, id="Q1"),
    pytest.param("quadrilateral", 2, id="Q2"),
]


def _mesh(cell, kind, dtype=jnp.float64):
    """Return a P07-C02 mesh: 6 x 5 on [0, 2] x [0, 1.5], the 200-cell unstructured mesh, or the warped 5 x 5."""
    if kind == "unstructured":
        m = red_refine(delaunay_box_mesh(6, 14, 3))
    elif kind == "warped":
        m = structured_quad_mesh((5, 5), (0.0, 0.0), (1.0, 1.0))
        x = np.array(m.nodes, dtype=np.float64)  # writable copy
        inner = np.all((x > 0.0) & (x < 1.0), axis=1)
        x[inner] += 0.06 * (np.sin(np.pi * x[inner, :1]) * np.sin(np.pi * x[inner, 1:]))
        m = QuadMesh(jnp.asarray(x), m.cells)
    else:
        make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
        m = make((6, 5), (0.0, 0.0), (2.0, 1.5))
    return eqx.tree_at(lambda t: t.nodes, m, m.nodes.astype(dtype))


def _single(cell, dtype=jnp.float64):
    """One reference-sized cell: triangle (0,0), (1,0), (0,1) or the unit square."""
    if cell == "triangle":
        return SimplexMesh(jnp.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=dtype), jnp.asarray([[0, 1, 2]]))
    return _cast(structured_quad_mesh((1, 1), (0.0, 0.0), (1.0, 1.0)), dtype)


def _cast(m, dtype):
    return eqx.tree_at(lambda t: t.nodes, m, m.nodes.astype(dtype))


def _dense(form, params=None):
    """Assembled matrix (float64 NumPy) from the exported BCOO (duplicates summed by todense)."""
    return np.asarray(form.to_bcoo(params).todense(), dtype=np.float64)


def _max_row_nnz(form, params=None):
    """Largest number of structurally distinct (row, col) pairs in one row of the assembled matrix."""
    idx = np.asarray(form.to_bcoo(params).indices)
    pairs = np.unique(idx[:, 0] * (int(idx.max()) + 1) + idx[:, 1])
    return int(np.bincount(pairs // (int(idx.max()) + 1)).max())


def _kappa(x):
    return 1.0 + 0.5 * jnp.sin(3.0 * x[..., 0]) * x[..., 1]


@pytest.mark.parametrize(("cell", "p", "kind", "area"), CASES)
def test_mass_sums_to_area(cell, p, kind, area):
    """Partition of unity: 1^T M 1 = int_Omega 1 = |Omega| (sum_a phi_a = 1 on every cell)."""
    form = MassForm(FunctionSpace(_mesh(cell, kind), p))
    m = _dense(form)
    n_dofs = m.shape[0]
    assert_roundoff(
        abs(float(m.sum()) - area),
        scale=area,
        n_ops=n_dofs * _max_row_nnz(form),
        dtype="float64",
        label=f"assembly.mass_area.{cell}{p}.{kind}",
    )


@pytest.mark.parametrize(("cell", "p", "kind", "area"), CASES)
def test_stiffness_rows_sum_to_zero(cell, p, kind, area):
    """Constants are in the kernel of the Laplacian: K 1 = 0 since sum_a grad phi_a = 0."""
    del area
    form = DiffusionForm(FunctionSpace(_mesh(cell, kind), p))
    k = _dense(form)
    assert_roundoff(
        float(np.max(np.abs(k @ np.ones(k.shape[0])))),
        scale=float(np.max(np.abs(k) @ np.ones(k.shape[0]))),
        n_ops=_max_row_nnz(form),
        dtype="float64",
        label=f"assembly.rowsum.{cell}{p}.{kind}",
    )


@pytest.mark.parametrize(("cell", "p", "kind", "area"), CASES)
def test_stiffness_symmetric(cell, p, kind, area):
    """Symmetry of the bilinear form int grad u . grad v: K = K^T."""
    del area
    space = FunctionSpace(_mesh(cell, kind), p)
    k = _dense(DiffusionForm(space))
    assert_roundoff(
        float(np.max(np.abs(k - k.T))),
        scale=float(np.max(np.abs(k))),
        n_ops=2 * space.rule.weights.size * space.element.n_local(),
        dtype="float64",
        label=f"assembly.symmetric.{cell}{p}.{kind}",
    )


@pytest.mark.parametrize(("cell", "p", "kind", "area"), CASES)
def test_stiffness_psd(cell, p, kind, area):
    """Positive semidefiniteness, a(v, v) = |v|_H1^2 >= 0, with a one-dimensional kernel (constants, connected mesh)."""
    del area
    k = _dense(DiffusionForm(FunctionSpace(_mesh(cell, kind), p)))
    lam = np.linalg.eigvalsh(k)
    n_dofs, lam_max = k.shape[0], float(lam[-1])
    label = f"assembly.psd.{cell}{p}.{kind}"
    assert_roundoff(min(float(lam[0]), 0.0), scale=lam_max, n_ops=n_dofs, dtype="float64", label=label)
    assert_roundoff(float(lam[0]), scale=lam_max, n_ops=n_dofs, dtype="float64", label=f"{label}.lam0")
    gap = float(lam[1]) - 1000.0 * roundoff_atol(n_dofs, lam_max, "float64")
    assert_positive([gap], scale=lam_max, label=f"{label}.lam1")


@pytest.mark.parametrize("p", [1, 2])
def test_matrix_free_equals_assembled(p):
    """Linearity of assembly: apply(u) = A u with A the exported BCOO (summed duplicates), kappa = 1 + 0.5 sin(3x) y.

    The BCOO stores every element entry (nse = n_cells n_loc^2: 1800 for P1, 7200 for P2 on 200 cells).
    """
    space = FunctionSpace(_mesh("triangle", "unstructured"), p)
    form, params = DiffusionForm(space), {"kappa": _kappa}
    u = jax.random.normal(jax.random.key(1), (space.dofmap.n_dofs,), dtype=jnp.float64)
    bcoo = form.to_bcoo(params)
    assert bcoo.nse == space.mesh.cells.shape[0] * space.element.n_local() ** 2
    assert bcoo.nse == (1800 if p == 1 else 7200)
    assembled = bcoo_operator(bcoo, frozenset()).mv(u)
    a = _dense(form, params)
    assert_roundoff(
        float(jnp.max(jnp.abs(form.apply(u, params) - assembled))),
        scale=float(np.max(np.abs(a) @ np.abs(np.asarray(u)))),
        n_ops=2 * _max_row_nnz(form, params),
        dtype="float64",
        label=f"assembly.matrix_free.P{p}",
    )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_element_matrices_are_jacobian(cell, p):
    """element_matrices is jax.jacfwd of the linear map element_apply (bitwise: the same call) on one cell."""
    space = FunctionSpace(_single(cell), p)
    form, params = DiffusionForm(space), {"kappa": _kappa}
    m = space.element.n_local()
    jac = jax.jacfwd(lambda ue: form.element_apply(ue, params))(jnp.zeros((1, m)))
    em = form.element_matrices(params)
    assert em.shape == (1, m, m)
    assert bool(jnp.array_equal(em[0], jac[0, :, 0, :]))


# Hand values on the reference cells (Hughes 2000, ch. 3): P1 triangle (0,0), (1,0), (0,1) and Q1 unit square.
_HAND = {
    ("triangle", "mass"): np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 24.0,
    ("triangle", "stiff"): np.array([[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]) / 2.0,
    ("quadrilateral", "mass"): np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36.0,
    ("quadrilateral", "stiff"): np.array([[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]]) / 6.0,
}


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_hand_values_reference_cell(cell):
    """P1 / Q1 mass and stiffness matrices of the reference cells equal the closed forms (|T| / 12 (1 + delta_ab))."""
    space = FunctionSpace(_single(cell), 1)
    n_ops = 4 * space.rule.weights.size
    for name, form in (("mass", MassForm(space)), ("stiff", DiffusionForm(space))):
        assert_array_roundoff(  # local (counterclockwise) order; the global node ids of the unit square differ
            form.element_matrices(None)[0],
            _HAND[(cell, name)],
            n_ops=n_ops,
            dtype="float64",
            label=f"assembly.hand.{cell}.{name}",
        )
    em = MassForm(space).element_matrices({"c": lambda x: jnp.full(x.shape[:-1], 3.0)})
    assert_array_roundoff(em[0], 3.0 * _HAND[(cell, "mass")], n_ops=n_ops, dtype="float64", label=f"assembly.c.{cell}")


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_viscous_kernel_and_energy(cell, p):
    """Korn form 2 eps(u) : eps(v): rigid motions (1, 0), (0, 1), (-y, x) are its kernel; (x, 0) has energy 2|Omega|."""
    space = FunctionSpace(_mesh(cell, "box"), p, components=2)
    form, params = ViscousForm(space), {"eta": lambda x: jnp.ones(x.shape[:-1])}
    a = _dense(form, params)
    x = np.asarray(space.coordinates("dof"))
    zero, one = np.zeros(len(x)), np.ones(len(x))
    for i, field in enumerate(((one, zero), (zero, one), (-x[:, 1], x[:, 0]))):
        u = np.stack(field, axis=1).reshape(-1)
        assert_roundoff(
            float(np.max(np.abs(np.asarray(form.apply(jnp.asarray(u), params))))),
            scale=float(np.max(np.abs(a) @ np.abs(u))),
            n_ops=2 * _max_row_nnz(form, params),
            dtype="float64",
            label=f"assembly.viscous_kernel.{cell}{p}.{i}",
        )
    u = np.stack((x[:, 0], zero), axis=1).reshape(-1)
    assert_roundoff(
        float(u @ a @ u) - 2.0 * 3.0,
        scale=float(np.abs(u) @ np.abs(a) @ np.abs(u)),
        n_ops=a.shape[0] * _max_row_nnz(form, params),
        dtype="float64",
        label=f"assembly.viscous_energy.{cell}{p}",
    )
    assert_roundoff(
        float(np.max(np.abs(a - a.T))),
        scale=float(np.max(np.abs(a))),
        n_ops=64,
        dtype="float64",
        label=f"assembly.viscous_sym.{cell}{p}",
    )


@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
def test_divergence_and_load(cell, p):
    """-int q div u: u = (x, y) gives sum_c (B u)_c = -2 |Omega|, rotation (-y, x) gives B u = 0; load int f phi_a."""
    mesh = _mesh(cell, "box")
    vel, pre = FunctionSpace(mesh, p, components=2), FunctionSpace(mesh, 1)
    form = DivergenceForm(vel, pre)
    x = np.asarray(vel.coordinates("dof"))
    n_ops = 4 * vel.rule.weights.size * vel.element.n_local()
    b = _dense(form)
    assert b.shape == (pre.dofmap.n_dofs, 2 * vel.dofmap.n_dofs)
    for i, (u, want) in enumerate(((x, -6.0), (np.stack((-x[:, 1], x[:, 0]), 1), 0.0))):
        bu = np.asarray(form.apply(jnp.asarray(u.reshape(-1)), None))
        scale = float(np.abs(b) @ np.abs(u.reshape(-1)) @ np.ones(len(bu)))
        assert_roundoff(bu.sum() - want, scale=scale, n_ops=n_ops, dtype="float64", label=f"assembly.div.{cell}{p}.{i}")
        if want == 0.0:
            assert_roundoff(
                float(np.max(np.abs(bu))),
                scale=scale,
                n_ops=n_ops,
                dtype="float64",
                label=f"assembly.div_rot.{cell}{p}",
            )
    load = LoadForm(vel)({"f": lambda y: jnp.stack([jnp.ones(y.shape[:-1]), y[..., 0]], axis=-1)})
    assert load.shape == (2 * vel.dofmap.n_dofs,)
    sums = np.asarray(load).reshape(-1, 2).sum(axis=0)
    assert_array_roundoff(sums, np.array([3.0, 3.0]), n_ops=n_ops, dtype="float64", label=f"assembly.load.{cell}{p}")


def test_pattern_matches_sparse_pattern():
    """pattern(free, free) is the SparsePattern of the element index layout; its values are the free-free CSR block."""
    space = FunctionSpace(_mesh("triangle", "box"), 2)
    form = DiffusionForm(space)
    free = np.setdiff1d(np.arange(space.dofmap.n_dofs), np.asarray(space.dofmap.boundary_dofs))
    pat = form.pattern(jnp.asarray(free), jnp.asarray(free))
    assert isinstance(pat, SparsePattern)
    assert pat.symmetric is True
    a = _dense(form)[np.ix_(free, free)]
    v = np.asarray(pat.values(form.element_matrices(None)))
    rows = np.repeat(np.arange(free.size), np.diff(np.asarray(pat.indptr)))
    block = np.zeros_like(a)
    block[rows, np.asarray(pat.indices)] = v
    assert_array_roundoff(block, a, n_ops=6, dtype="float64", label="assembly.pattern")
    idx = np.asarray(form.to_bcoo(None).indices)
    loc = np.full(space.dofmap.n_dofs, -1)
    loc[free] = np.arange(free.size)
    lr, lc = loc[idx[:, 0]], loc[idx[:, 1]]
    keep = (lr >= 0) & (lc >= 0)
    assert pat.nnz == np.unique(lr[keep] * free.size + lc[keep]).size
    assert form.pattern(jnp.asarray(free), jnp.asarray(free)).nnz == pat.nnz
    half = jnp.asarray(free[: free.size // 2])
    assert MassForm(space).pattern(half, half).symmetric is True


@pytest.mark.slow  # measured 13 s to 17 s per case under load: first eager dispatch of every primitive per dtype
@pytest.mark.parametrize(("cell", "p"), ELEMENTS)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(cell, p, dtype):
    """Dtype contract: float32 stays float32 (float64 too) in apply, element_matrices, to_bcoo, LoadForm; jit=eager."""
    make = structured_simplex_mesh if cell == "triangle" else structured_quad_mesh
    space = FunctionSpace(_cast(make((2, 2), (0.0, 0.0), (2.0, 1.5)), dtype), p)
    form, params = DiffusionForm(space), {"kappa": _kappa}
    u = jnp.linspace(-1.0, 1.0, space.dofmap.n_dofs, dtype=dtype)
    y = form.apply(u, params)
    em = form.element_matrices(params)
    load = LoadForm(space)({"f": lambda x: x[..., 0]})
    for arr in (y, em, form.to_bcoo(params).data, load, MassForm(space).apply(u, None)):
        assert arr.dtype == dtype
    assert y.shape == (space.dofmap.n_dofs,)
    assert em.shape == (space.mesh.cells.shape[0], space.element.n_local(), space.element.n_local())
    jy = eqx.filter_jit(lambda f, v: f.apply(v, params))(form, u)
    tag = np.dtype(dtype).name
    assert_array_roundoff(
        jy,
        y,
        n_ops=4 * space.rule.weights.size * space.element.n_local(),
        dtype=tag,
        label=f"assembly.jit.{cell}{p}.{tag}",
    )


def test_vmap_apply():
    """The map apply is batchable over coefficient vectors: vmap equals the per-vector loop (the same linear map)."""
    space = FunctionSpace(_mesh("triangle", "box"), 2)
    form = DiffusionForm(space)
    batch = jax.random.normal(jax.random.key(2), (3, space.dofmap.n_dofs))
    out = jax.vmap(lambda v: form.apply(v, {"kappa": _kappa}))(batch)
    for b in range(3):
        assert_array_roundoff(
            out[b], form.apply(batch[b], {"kappa": _kappa}), n_ops=200, dtype="float64", label="assembly.vmap"
        )


def _grad_case(name):
    """Return (function, primal) for one check_grads case on the 2 x 2 P2 mesh (jitted, float64)."""
    mesh = structured_simplex_mesh((2, 2), (0.0, 0.0), (2.0, 1.5))
    space, vel = FunctionSpace(mesh, 2), FunctionSpace(mesh, 2, components=2)
    u0 = jax.random.normal(jax.random.key(3), (space.dofmap.n_dofs,))
    w0 = jax.random.normal(jax.random.key(4), (2 * vel.dofmap.n_dofs,))
    if name == "apply":
        return (lambda u: DiffusionForm(space).apply(u, {"kappa": _kappa})), u0
    if name == "coefficient":
        return (lambda a: DiffusionForm(space).element_matrices({"kappa": lambda x: 1.0 + a * x[..., 0] ** 2})), 0.3
    if name == "nodes":

        def by_nodes(nodes):
            s = eqx.tree_at(lambda t: t.mesh.nodes, space, nodes)
            load = LoadForm(s)({"f": lambda x: jnp.sin(x[..., 0])})
            return jnp.concatenate([DiffusionForm(s).apply(u0, None), load, MassForm(s).to_bcoo(None).data])

        return by_nodes, mesh.nodes
    if name == "viscous":
        return (lambda w: ViscousForm(vel).apply(w, {"eta": _kappa})), w0
    return (lambda w: DivergenceForm(vel, space).apply(w, None)), w0


@pytest.mark.parametrize("name", ["apply", "coefficient", "nodes", "viscous", "divergence"])
def test_check_grads(name):
    """Forms are linear in u and smooth in coefficients and node coordinates: check_grads order 1, fwd and rev."""
    fn, x0 = _grad_case(name)
    check_grads(jax.jit(fn), (jnp.asarray(x0),), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted apply calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    form = DiffusionForm(FunctionSpace(_mesh("quadrilateral", "box"), 1))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(f, u):
        return f.apply(u, None)

    u = jnp.arange(form.trial.dofmap.n_dofs, dtype=jnp.float64)
    first = run(form, u)
    second = run(form, 2.0 * u)
    assert_array_roundoff(second, 2.0 * first, n_ops=40, dtype="float64", label="assembly.retrace")


def test_int_config_accepted():
    """Integer coefficients are accepted: c(x) = 2 (a Python int) gives twice the unit mass matrix."""
    space = FunctionSpace(_single("triangle"), 1)
    em = MassForm(space).element_matrices({"c": lambda x: 2})
    assert em.dtype == jnp.float64
    assert_array_roundoff(em[0], 2.0 * _HAND[("triangle", "mass")], n_ops=24, dtype="float64", label="assembly.int")


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda s, v: DiffusionForm(v), "components"),
        (lambda s, v: ViscousForm(s), "components"),
        (lambda s, v: DivergenceForm(s, s), "components"),
        (lambda s, v: DivergenceForm(v, v), "components"),
    ],
    ids=["diffusion-vector", "viscous-scalar", "divergence-scalar-trial", "divergence-vector-test"],
)
def test_invalid_config_raises(make, match):
    """DiffusionForm needs a scalar space; ViscousForm a 2-component space; DivergenceForm vector trial, scalar test."""
    mesh = _mesh("triangle", "box")
    with pytest.raises(ValueError, match=match):
        make(FunctionSpace(mesh, 1), FunctionSpace(mesh, 1, components=2))

"""Unit tests for cfdlab.fem.stokes: Taylor-Hood and PSPG Stokes, inf-sup diagnostic (contract sections 3.9 and 9).

Taylor and Hood 1973 (P2-P1), Hughes, Franca and Balestra 1986 (PSPG P1-P1), Malkus 1981 and Chapelle and Bathe
1993 (inf-sup eigenproblem). The D4 checklist: hand values (hydrostatic states, a 2 x 2 eigenproblem),
consistency on polynomial fields, the PSPG velocity order (section 9 table), symmetric constrained operators and
their CSR values, dtypes, jit, check_grads, retracing and the ValueError rules.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sps
import sympy as sp
from jax.experimental import sparse as jsparse
from jax.test_util import check_grads

from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.stokes import PSPGStokes, StokesSolution, TaylorHoodStokes, discrete_inf_sup
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

X, Y = sp.symbols("x y")


def _spaces(pair, n, dtype=jnp.float64):
    mesh = structured_simplex_mesh((n, n), (0.0, 0.0), (1.0, 1.0))
    mesh = eqx.tree_at(lambda m: m.nodes, mesh, mesh.nodes.astype(dtype))
    pu = 2 if pair == "TH" else 1
    return FunctionSpace(mesh, pu, components=2), FunctionSpace(mesh, 1)


def _problem(pair, n, walls="no_slip", dtype=jnp.float64):
    vel, pre = _spaces(pair, n, dtype)
    if pair == "TH":
        return TaylorHoodStokes(vel, pre, walls)
    return PSPGStokes(vel, pre, walls=walls)


def _lambdify(exprs):
    fns = [sp.lambdify((X, Y), e, "jax") for e in exprs]

    def f(x):
        vals = [jnp.broadcast_to(jnp.asarray(fn(x[..., 0], x[..., 1]), dtype=x.dtype), x.shape[:-1]) for fn in fns]
        return jnp.stack(vals, axis=-1) if len(vals) > 1 else vals[0]

    return f


def _forcing(u, p, eta):
    """Strong momentum forcing f = -div(2 eta eps(u)) + grad p (SymPy)."""
    grad = [[sp.diff(u[i], v) for v in (X, Y)] for i in range(2)]
    sig = [[eta * (grad[i][j] + grad[j][i]) for j in range(2)] for i in range(2)]
    return [sp.simplify(-sp.diff(sig[i][0], X) - sp.diff(sig[i][1], Y) + sp.diff(p, (X, Y)[i])) for i in range(2)]


def _params(u, p, eta):
    return {"eta": _lambdify([eta]), "f": _lambdify(_forcing(u, p, eta))}


def _free_matrix(prob, params):
    return np.asarray(prob.operator(params).as_matrix())


@pytest.mark.parametrize("pair", ["TH", "PSPG"])
@pytest.mark.parametrize("walls", ["no_slip", "free_slip"])
def test_hydrostatic_state(pair, walls):
    """Hand solution: f = grad p with p = 0.7 x - 0.2 y gives u_h = 0 and p_h = p - mean(p) exactly.

    Both pairs contain the state (u = 0 in V_h, p linear in Q_h) and the PSPG term vanishes (grad p - f = 0).
    Forward error against ||K_FF^-1||_inf max (|K||w| + |b|) (section 2.2), n_ops = 2 max_row_nnz.
    """
    prob = _problem(pair, 3, walls)
    params = _params([sp.Integer(0), sp.Integer(0)], 0.7 * X - 0.2 * Y, 1 + 0.5 * X)
    sol = prob.solve(params, prob.sparse_direct(params))
    assert isinstance(sol, StokesSolution)
    x = np.asarray(prob.pressure.coordinates("dof"))
    p = 0.7 * x[:, 0] - 0.2 * x[:, 1] - (0.7 - 0.2) / 2.0
    w = np.concatenate([np.asarray(sol.velocity).reshape(-1), np.asarray(sol.pressure)])
    exact = np.concatenate([np.zeros(sol.velocity.size), p])
    k = _free_matrix(prob, params)
    kinv = float(np.max(np.sum(np.abs(np.linalg.inv(k)), axis=1)))
    b_scale = float(np.max(np.abs(np.asarray(prob._load(params)))))
    scale = kinv * (float(np.max(np.abs(k) @ np.abs(exact[prob._constraint.free()]))) + b_scale)
    nnz = int(np.max(np.count_nonzero(k, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(w - exact))),
        scale=scale,
        n_ops=2 * nnz,
        dtype="float64",
        label=f"stokes.hydro.{pair}.{walls}",
    )
    m = np.asarray(prob.pressure.measure("dof"))
    assert_roundoff(
        float(m @ np.asarray(sol.pressure)),
        scale=float(m @ np.abs(np.asarray(sol.pressure))),
        n_ops=x.shape[0],
        dtype="float64",
        label=f"stokes.mean.{pair}.{walls}",
    )


def _consistency_fields(pair):
    if pair == "TH":  # quadratic div-free u, linear p, linear eta
        u = [X**2 - X * Y + 0.3 * Y**2, -0.4 * X**2 - 2 * X * Y + 0.5 * Y**2]
        return u, 0.7 * X - 0.2 * Y, 1 + 0.5 * X + 0.25 * Y
    u = [0.3 + 0.5 * X - 0.2 * Y, 0.1 + 0.4 * X - 0.5 * Y]  # linear div-free u, constant eta
    return u, 0.7 * X - 0.2 * Y, sp.Float(1.3)


@pytest.mark.parametrize("pair", ["TH", "PSPG"])
def test_consistency(pair):
    """Galerkin orthogonality: the residual of the interpolants of an exact polynomial Stokes solution vanishes.

    TH: u quadratic and div-free, p linear, eta = 1 + x/2 + y/4, f = -div(2 eta eps(u)) + grad p (SymPy); PSPG:
    u linear, eta constant, so grad p - f = 0 and the PSPG terms vanish. Interior velocity rows (no boundary
    term) and every continuity row: assert_roundoff(max |r|, scale = max (|K||w| + |b|), n_ops = 2 max_row_nnz),
    K the full saddle matrix (jax.jacfwd of the residual).
    """
    prob = _problem(pair, 3)
    u_ex, p_ex, eta = _consistency_fields(pair)
    params = _params(u_ex, p_ex, eta)
    u = prob.velocity.interpolate(_lambdify(u_ex))
    p = prob.pressure.interpolate(_lambdify([p_ex]))
    ru, rp = prob.residual(u, p, params)
    n_u2 = u.size
    w = jnp.concatenate([u, p])
    k = np.asarray(jax.jacfwd(lambda v: jnp.concatenate(prob.residual(v[:n_u2], v[n_u2:], params)))(w))
    b = np.abs(np.asarray(prob._load(params)))
    terms = np.abs(k) @ np.abs(np.asarray(w)) + b
    bnd = np.asarray(prob.velocity.dofmap.boundary_dofs)
    interior = np.setdiff1d(np.arange(n_u2), np.concatenate([2 * bnd, 2 * bnd + 1]))
    rows = np.concatenate([interior, n_u2 + np.arange(p.size)])
    r = np.concatenate([np.asarray(ru), np.asarray(rp)])[rows]
    nnz = int(np.max(np.count_nonzero(k, axis=1)))
    assert_roundoff(
        float(np.max(np.abs(r))),
        scale=float(np.max(terms[rows])),
        n_ops=2 * nnz,
        dtype="float64",
        label=f"stokes.consistency.{pair}",
    )


@pytest.mark.slow
def test_pspg_velocity_order():
    """PSPG P1-P1 velocity converges at O(h^2) in L2 (section 9; Hughes, Franca and Balestra 1986).

    No slip, u = curl(sin^2(pi x) sin^2(pi y)), p = cos(pi x) cos(pi y), eta = 1, delta = 1/3, N = 16, 32, 64;
    assert_convergence_order(expected = 2, reference_abs = ||u||_L2, n_ops_hint = 2 max_row_nnz).
    """
    psi = sp.sin(sp.pi * X) ** 2 * sp.sin(sp.pi * Y) ** 2
    u_ex = [sp.diff(psi, Y), -sp.diff(psi, X)]
    p_ex = sp.cos(sp.pi * X) * sp.cos(sp.pi * Y)
    params = _params(u_ex, p_ex, sp.Integer(1))
    u_fn = _lambdify(u_ex)
    grad_fn = _lambdify([sp.diff(u_ex[i], v) for i in range(2) for v in (X, Y)])
    p_fn = _lambdify([p_ex])

    def exact(x):
        return u_fn(x), grad_fn(x).reshape(*x.shape[:-1], 2, 2), p_fn(x)

    hs, errs = [], []
    for n in (16, 32, 64):
        prob = _problem("PSPG", n)
        sol = prob.solve(params, prob.sparse_direct(params))
        hs.append(1.0 / n)
        errs.append(float(prob.error_norms(sol, exact)[0]))
    ref = float(sp.sqrt(sp.integrate(sp.integrate(u_ex[0] ** 2 + u_ex[1] ** 2, (X, 0, 1)), (Y, 0, 1))))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=ref, label="stokes.pspg.order", n_ops_hint=2 * 14)


@pytest.mark.parametrize("pair", ["TH", "PSPG"])
@pytest.mark.parametrize("walls", ["no_slip", "free_slip"])
def test_operator_symmetric_and_csr(pair, walls):
    """The constrained saddle operator is symmetric and the CSR values of sparse_direct are its matrix."""
    prob = _problem(pair, 2, walls)
    params = _params([sp.Integer(0), sp.Integer(0)], X, 1 + X * Y)
    dense = _free_matrix(prob, params)
    sd = prob.sparse_direct(params)
    assert sd.pattern.symmetric
    nf = dense.shape[0]
    csr = sps.csr_matrix(
        (np.asarray(sd.values), np.asarray(sd.pattern.indices), np.asarray(sd.pattern.indptr)), (nf, nf)
    )
    n_ops = 4 * prob.velocity.cells.shape[1]
    assert_array_roundoff(csr.toarray(), dense, n_ops=n_ops, dtype="float64", label=f"stokes.csr.{pair}.{walls}")
    assert_roundoff(
        float(np.max(np.abs(dense - dense.T))),
        scale=float(np.max(np.abs(dense))),
        n_ops=n_ops,
        dtype="float64",
        label=f"stokes.symmetric.{pair}.{walls}",
    )
    visc, div = prob.blocks(params)
    assert type(visc).__name__ == "ViscousForm"
    assert type(div).__name__ == "DivergenceForm"


def test_inf_sup_hand_value():
    """2 x 2 hand case: A = I, B = [[1, 0], [0, 0]], M_p = I gives S = diag(1, 0): eigenvalues (0, 1), one zero.

    Dense and BCOO inputs agree; a stabilization block C = diag(0, 2) lifts the zero mode to 2 (PSPG form).
    """
    a, b, m = np.eye(2), np.array([[1.0, 0.0], [0.0, 0.0]]), np.eye(2)
    eigs, zeros = discrete_inf_sup(a, b, m, n_eigs=2)
    assert zeros == 1
    assert_array_roundoff(eigs, np.array([0.0, 1.0]), n_ops=8, dtype="float64", label="stokes.infsup.hand")
    eb, zb = discrete_inf_sup(*(jsparse.BCOO.fromdense(jnp.asarray(t)) for t in (a, b, m)), n_eigs=4)
    assert zb == 1
    assert eb.shape == (2,)
    assert_array_roundoff(eb, eigs, n_ops=8, dtype="float64", label="stokes.infsup.bcoo")
    ec, zc = discrete_inf_sup(a, b, m, n_eigs=2, c=np.diag([0.0, 2.0]))
    assert zc == 0
    assert_array_roundoff(ec, np.array([1.0, 2.0]), n_ops=8, dtype="float64", label="stokes.infsup.c")


@pytest.mark.parametrize(("pair", "want"), [("TH", 1), ("P1P1", 8)])
def test_inf_sup_zero_modes(pair, want):
    """Pressure null modes on the 4 x 4 no-slip square: Taylor-Hood 1 (constants), P1-P1 8 (contract P07-C05)."""
    from cfdlab.fem.forms import DiffusionForm, DivergenceForm, MassForm

    mesh = structured_simplex_mesh((4, 4), (0.0, 0.0), (1.0, 1.0))
    pu = 2 if pair == "TH" else 1
    scalar, vel, pre = FunctionSpace(mesh, pu), FunctionSpace(mesh, pu, components=2), FunctionSpace(mesh, 1)
    k = np.asarray(DiffusionForm(scalar).to_bcoo(None).todense())
    a = np.kron(k, np.eye(2))
    bnd = np.asarray(vel.dofmap.boundary_dofs)
    free = np.setdiff1d(np.arange(a.shape[0]), np.concatenate([2 * bnd, 2 * bnd + 1]))
    b = np.asarray(DivergenceForm(vel, pre).to_bcoo(None).todense())[:, free]
    m = MassForm(pre).to_bcoo(None)
    eigs, zeros = discrete_inf_sup(a[np.ix_(free, free)], b, m, n_eigs=pre.dofmap.n_dofs)
    assert zeros == want
    assert eigs.shape == (pre.dofmap.n_dofs,)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too) in residual and operator; jit equals eager."""
    prob = _problem("TH", 2, dtype=dtype)
    params = _params(*_consistency_fields("TH"))
    u = jnp.linspace(0.0, 1.0, prob.velocity.dofmap.n_dofs * 2, dtype=dtype)
    p = jnp.linspace(-1.0, 1.0, prob.pressure.dofmap.n_dofs, dtype=dtype)
    ru, rp = prob.residual(u, p, params)
    assert ru.dtype == rp.dtype == dtype
    v = jnp.ones(prob._constraint.free().shape, dtype=dtype)
    assert prob.operator(params).mv(v).dtype == dtype

    @eqx.filter_jit
    def run(pr, a, b):
        return pr.residual(a, b, params)

    tag = np.dtype(dtype).name
    ju, jp = run(prob, u, p)
    assert_array_roundoff(ju, ru, n_ops=200, dtype=tag, label=f"stokes.jit.u.{tag}")
    assert_array_roundoff(jp, rp, n_ops=200, dtype=tag, label=f"stokes.jit.p.{tag}")


@pytest.mark.parametrize("pair", ["TH", "PSPG"])
def test_check_grads_residual(pair):
    """The residual is linear in (u, p) and smooth in the node coordinates: check_grads order 1, fwd and rev."""
    prob = _problem(pair, 1)
    params = _params(*_consistency_fields(pair))

    def res(u, p, nodes):
        pr = eqx.tree_at(lambda q: (q._system.velocity.mesh.nodes, q._system.pressure.mesh.nodes), prob, (nodes, nodes))
        return jnp.concatenate(pr.residual(u, p, params))

    u = jax.random.normal(jax.random.key(0), (prob.velocity.dofmap.n_dofs * 2,))
    p = jax.random.normal(jax.random.key(1), (prob.pressure.dofmap.n_dofs,))
    check_grads(jax.jit(res), (u, p, prob.velocity.mesh.nodes), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted residual calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    prob = _problem("PSPG", 2)
    params = _params(*_consistency_fields("PSPG"))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(pr, a, b):
        return pr.residual(a, b, params)

    u = jnp.ones(prob.velocity.dofmap.n_dofs * 2)
    p = jnp.ones(prob.pressure.dofmap.n_dofs)
    first, second = run(prob, u, p), run(prob, 2.0 * u, p)
    assert first[0].shape == second[0].shape == u.shape


def test_int_config_accepted():
    """Integer box bounds and delta are accepted and stored as floats (section 2.2)."""
    vel, pre = _spaces("PSPG", 2)
    prob = PSPGStokes(vel, pre, 1, "free_slip", (0, 0), (1, 1))
    assert isinstance(prob.delta, float)
    assert prob.lower == (0.0, 0.0)
    assert isinstance(prob.upper[0], float)
    th = TaylorHoodStokes(*_spaces("TH", 2), "no_slip", (0, 0), (1, 1))
    assert isinstance(th.lower[1], float)


def _other_mesh_pair():
    vel, _ = _spaces("TH", 2)
    return TaylorHoodStokes(vel, FunctionSpace(structured_simplex_mesh((3, 3), (0, 0), (1, 1)), 1), "no_slip")


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: TaylorHoodStokes(*_spaces("PSPG", 2), "no_slip"), "velocity"),
        (lambda: TaylorHoodStokes(_spaces("TH", 2)[0], _spaces("TH", 2)[0], "no_slip"), "pressure"),
        (_other_mesh_pair, "mesh"),
        (lambda: PSPGStokes(*_spaces("TH", 2)), "velocity"),
        (lambda: PSPGStokes(*_spaces("PSPG", 2), delta=0.0), "delta"),
        (lambda: discrete_inf_sup(np.eye(2), np.eye(2), np.eye(2), n_eigs=1), "n_eigs"),
    ],
    ids=["th-velocity-degree", "th-pressure-degree", "th-mesh", "pspg-degree", "pspg-delta", "inf-sup-n-eigs"],
)
def test_invalid_config_raises(make, match):
    """Invalid config: wrong degrees, unshared meshes, delta <= 0 and n_eigs < 2 raise (section 2.2 table)."""
    with pytest.raises(ValueError, match=match):
        make()

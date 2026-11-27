"""Unit tests of cfdlab.linalg.poisson (contract phase-02 sections 2.2, 4.1, 14 row 7, test_poisson_matches_derivative).

Laws checked: the order-2 cell-centered Laplacian with ghost closures u_g = -u_0 (Dirichlet) and
u_g = u_0 (Neumann) is symmetric positive semi-definite (Golub and Van Loan 2013, section 4.1);
its spectrum is the analytic tensor sum (Schumann and Sweet 1988); it equals the Phase 01
Derivative sum bitwise (Fornberg 1988); the interior truncation error is O(h^2).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import Dirichlet, GhostBC, Neumann, Periodic
from cfdlab.core.field import make_field
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.derivative import Derivative
from cfdlab.grids.uniform import UniformGrid
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

D, N, P = "dirichlet", "neumann", "periodic"
KIND_SETS = {
    "dd": ((D, D), (D, D)),
    "nn": ((N, N), (N, N)),
    "pp": ((P, P), (P, P)),
    "mixed": ((D, N), (P, P)),
    "dn_pp": ((N, D), (D, D)),
}


def _grid(shape, halo=1, upper=None):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return UniformGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=upper, halo=halo)


def _problem(key, n=6, sigma=0.0, halo=1):
    return PoissonProblem(grid=_grid((n, n), halo=halo), kinds=KIND_SETS[key], sigma=sigma)


def _dense(problem, dtype=jnp.float64):
    n = int(np.prod(problem.grid.shape))
    f = lambda v: problem.apply(v.reshape(problem.grid.shape)).reshape(n)  # noqa: E731
    return np.asarray(jax.jacfwd(f)(jnp.zeros(n, dtype)))


def _rand(shape, seed=0, dtype=jnp.float64):
    return jax.random.normal(jax.random.key(seed), shape, dtype)


# --------------------------------------------------------------------------------------------
# static validation
# --------------------------------------------------------------------------------------------

INVALID = {
    "kinds_length": lambda: PoissonProblem(grid=_grid((4, 4)), kinds=((D, D),), sigma=0.0),
    "periodic_one_side": lambda: PoissonProblem(grid=_grid((4, 4)), kinds=((P, D), (D, D)), sigma=0.0),
    "sigma_negative": lambda: PoissonProblem(grid=_grid((4, 4)), kinds=((D, D), (D, D)), sigma=-1.0),
    "grid_halo": lambda: PoissonProblem(grid=_grid((4, 4), halo=0), kinds=((D, D), (D, D)), sigma=0.0),
    "coarsen_odd": lambda: PoissonProblem(grid=_grid((6, 5)), kinds=((D, D), (D, D)), sigma=0.0).coarsen(),
}
MATCH = {
    "kinds_length": "kinds",
    "periodic_one_side": "periodic",
    "sigma_negative": "sigma",
    "grid_halo": "halo",
    "coarsen_odd": "shape",
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Invalid static configuration raises ValueError naming the offending field (contract section 2.2)."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        INVALID[rule]()


# --------------------------------------------------------------------------------------------
# hand values
# --------------------------------------------------------------------------------------------


def test_apply_hand_values_1d():
    """Hand values of -u'' with ghosts u_g = -u_0 (Dirichlet), u_g = u_0 (Neumann), h = 1, sigma = 0.5."""
    g = _grid((4,), upper=(4.0,))
    p = PoissonProblem(grid=g, kinds=((N, D),), sigma=0.5)
    e0 = jnp.array([1.0, 0.0, 0.0, 0.0])
    e3 = jnp.array([0.0, 0.0, 0.0, 1.0])
    # Neumann low: -(u_g - 2u_0 + u_1) = -(1 - 2) = 1 at cell 0; neighbor -u_0 = -1 at cell 1.
    np.testing.assert_array_equal(np.asarray(p.apply(e0)), np.array([1.5, -1.0, 0.0, 0.0]))
    # Dirichlet high: -(u_2 - 2u_3 + (-u_3)) = 3 at cell 3.
    np.testing.assert_array_equal(np.asarray(p.apply(e3)), np.array([0.0, 0.0, -1.0, 3.5]))


def test_periodic_1d_hand_value():
    """Periodic -u'' on [0, 4] (h = 1) of a unit spike gives the stencil (-1, 2, -1)."""
    p = PoissonProblem(grid=_grid((4,), upper=(4.0,)), kinds=((P, P),), sigma=0.0)
    out = p.apply(jnp.array([0.0, 1.0, 0.0, 0.0]))
    np.testing.assert_array_equal(np.asarray(out), np.array([-1.0, 2.0, -1.0, 0.0]))


def test_apply_abs_hand_values():
    """apply_abs sums term magnitudes: Neumann ghost contributes |u_0|, so ones give (1 + 2 + 1)/h^2 + sigma."""
    g = _grid((3,), upper=(3.0,))
    p = PoissonProblem(grid=g, kinds=((N, N),), sigma=0.25)
    out = p.apply_abs(jnp.ones(3))
    np.testing.assert_array_equal(np.asarray(out), np.full(3, 4.25))
    pd = PoissonProblem(grid=g, kinds=((D, D),), sigma=0.0)
    np.testing.assert_array_equal(np.asarray(pd.apply_abs(jnp.ones(3))), np.full(3, 4.0))


@pytest.mark.parametrize("key", list(KIND_SETS))
def test_apply_abs_bounds_apply(key):
    """Triangle inequality: |A u| <= apply_abs(u) entrywise, and apply_abs(u) = apply_abs(|u|) >= 0."""
    p = _problem(key, sigma=0.3)
    u = _rand((6, 6), 1)
    excess = float(jnp.max(jnp.abs(p.apply(u)) - p.apply_abs(u)))  # <= 0 up to round-off (equality when signs agree)
    assert_roundoff(
        max(excess, 0.0), scale=float(jnp.max(p.apply_abs(u))), n_ops=8, dtype="float64", label=f"abs_bound[{key}]"
    )
    np.testing.assert_array_equal(np.asarray(p.apply_abs(u)), np.asarray(p.apply_abs(jnp.abs(u))))
    assert float(jnp.min(p.apply_abs(u))) >= 0.0


# --------------------------------------------------------------------------------------------
# equality with the Phase 01 Derivative sum, diagonal, spectrum
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("halo", [1, 2])
@pytest.mark.parametrize("key", list(KIND_SETS))
def test_poisson_matches_derivative(key, halo):
    """PoissonProblem.apply equals the negated Phase 01 second-derivative sum bitwise (Fornberg 1988)."""
    p = _problem(key, n=7, halo=halo)
    rules = tuple(
        tuple(
            Periodic()
            if k == P
            else Dirichlet(lambda x, t, q: jnp.zeros((*x.shape[:-1], 1), x.dtype))
            if k == D
            else Neumann(lambda x, t, q: jnp.zeros((*x.shape[:-1], 1), x.dtype))
            for k in pair
        )
        for pair in p.kinds
    )
    bc = GhostBC(rules=rules, order=2)
    u = _rand((7, 7), 2)
    f = make_field(u[..., None], p.grid, "cell", ("u",))
    total = None
    for d in range(2):
        term = Derivative(CentralDifference(order=2, axis=d, derivative=2), bc)(f, 0.0, None).data[..., 0]
        total = term if total is None else total + term
    np.testing.assert_array_equal(np.asarray(p.apply(u)), np.asarray(-total))


@pytest.mark.parametrize("sigma", [0.0, 2.5])
@pytest.mark.parametrize("key", list(KIND_SETS))
def test_diagonal_matches_dense(key, sigma):
    """diagonal() equals the diagonal of the Jacobian of apply (Neumann, Dirichlet and periodic closures)."""
    p = _problem(key, n=5, sigma=sigma)
    dense = _dense(p)
    diag = np.asarray(p.diagonal())
    assert diag.shape == p.grid.shape
    assert_array_roundoff(diag.reshape(-1), np.diag(dense), n_ops=4, dtype="float64", label=f"diag[{key}][{sigma}]")


def test_diagonal_periodic_single_cell_axis():
    """A periodic axis with one cell has u_{-1} = u_{+1} = u_0, so its second difference is zero."""
    p = PoissonProblem(grid=_grid((1, 4)), kinds=((P, P), (D, D)), sigma=0.0)
    dense = _dense(p)
    assert_array_roundoff(
        np.asarray(p.diagonal()).reshape(-1), np.diag(dense), n_ops=4, dtype="float64", label="diag_single_cell"
    )


@pytest.mark.parametrize("sigma", [0.0, 1.5])
@pytest.mark.parametrize("key", list(KIND_SETS))
def test_eigenvalues_match_dense_spectrum(key, sigma):
    """Analytic tensor-sum eigenvalues (Schumann and Sweet 1988) equal numpy.linalg.eigvalsh of the dense matrix."""
    p = _problem(key, n=6, sigma=sigma)
    lam = np.asarray(p.eigenvalues())
    assert lam.shape == p.grid.shape
    ev = np.linalg.eigvalsh(_dense(p))
    assert_array_roundoff(np.sort(lam.reshape(-1)), ev, n_ops=36, dtype="float64", label=f"eig[{key}][{sigma}]")


@pytest.mark.parametrize("key", list(KIND_SETS))
def test_dense_matrix_symmetric_psd(key):
    """Symmetric positive semi-definite for every combination: max|A - A^T| at round-off, eigenvalues >= 0."""
    p = _problem(key, n=6)
    a = _dense(p)
    assert_roundoff(float(np.max(np.abs(a - a.T))), scale=float(np.max(np.abs(a))), n_ops=1, dtype="float64", label=key)
    ev = np.linalg.eigvalsh(a)
    lmin_floor = -10.0 * 36 * np.finfo(np.float64).eps * float(ev[-1])  # round-off-level negative values only
    assert float(ev[0]) >= lmin_floor


def test_pure_neumann_has_null_space_and_dirichlet_does_not():
    """Constants span the kernel of pure-Neumann/periodic -Lap (zero eigenvalue); Dirichlet or sigma > 0 removes it."""
    ones = jnp.ones((6, 6))
    for key in ("nn", "pp"):
        out = _problem(key).apply(ones)
        assert_roundoff(float(jnp.max(jnp.abs(out))), scale=1.0, n_ops=8, dtype="float64", label=f"kernel[{key}]")
    assert float(np.min(np.asarray(_problem("dd").eigenvalues()))) > 0.0
    assert float(np.min(np.asarray(_problem("nn", sigma=0.5).eigenvalues()))) > 0.0


def test_sigma_shifts_spectrum_exactly():
    """Helmholtz shift: eigenvalues of -Lap + sigma I are those of -Lap plus sigma."""
    a = np.asarray(_problem("mixed", sigma=0.0).eigenvalues())
    b = np.asarray(_problem("mixed", sigma=3.0).eigenvalues())
    assert_array_roundoff(b, a + 3.0, n_ops=2, dtype="float64", label="sigma_shift")


# --------------------------------------------------------------------------------------------
# order of accuracy (interior rows; boundary rows of a cell-centered closure are O(1) in truncation)
# --------------------------------------------------------------------------------------------


def test_interior_truncation_error_second_order():
    """-Lap_h u = 2 pi^2 u + O(h^2) at interior cells for u = sin(pi x) sin(pi y) (Taylor expansion)."""
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        g = _grid((n, n))
        p = PoissonProblem(grid=g, kinds=((D, D), (D, D)), sigma=0.0)
        xy = g.coordinates("cell")
        u = jnp.sin(jnp.pi * xy[..., 0]) * jnp.sin(jnp.pi * xy[..., 1])
        err = jnp.abs(p.apply(u) - 2.0 * jnp.pi**2 * u)[1:-1, 1:-1]
        hs.append(1.0 / n)
        errs.append(float(jnp.max(err)))
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=2.0 * np.pi**2, label="poisson_interior_truncation", n_ops_hint=8
    )


# --------------------------------------------------------------------------------------------
# lineax operator
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", list(KIND_SETS))
def test_operator_tags_and_mv(key):
    """operator() is a symmetric PSD-tagged FunctionLinearOperator whose mv is apply."""
    p = _problem(key, sigma=0.2)
    op = p.operator(jnp.float64)
    assert isinstance(op, lx.FunctionLinearOperator)
    assert lx.is_symmetric(op)
    assert lx.is_positive_semidefinite(op)
    assert op.in_structure().shape == p.grid.shape
    assert op.in_structure().dtype == jnp.float64
    u = _rand(p.grid.shape, 4)
    np.testing.assert_array_equal(np.asarray(op.mv(u)), np.asarray(p.apply(u)))


def test_operator_float32_structure():
    """operator(float32) carries float32 structure and float32 output."""
    p = _problem("dd")
    op = p.operator(jnp.float32)
    assert op.in_structure().dtype == jnp.float32
    assert op.mv(jnp.ones(p.grid.shape, jnp.float32)).dtype == jnp.float32


@pytest.mark.parametrize("n", [16, 24])
def test_symmetry_defect_of_apply(n):
    """<A x, y> = <x, A y> at round-off with scale sum(apply_abs(x)|y|) + sum(|x| apply_abs(y)) (Higham 2002)."""
    p = PoissonProblem(grid=_grid((n, n)), kinds=KIND_SETS["mixed"], sigma=0.7)
    kx, ky = jax.random.split(jax.random.key(3))
    x = jax.random.normal(kx, (n, n))
    y = jax.random.normal(ky, (n, n))
    defect = float(jnp.sum(p.apply(x) * y) - jnp.sum(x * p.apply(y)))
    scale = float(jnp.sum(p.apply_abs(x) * jnp.abs(y)) + jnp.sum(jnp.abs(x) * p.apply_abs(y)))
    assert_roundoff(defect, scale=scale, n_ops=n * n + 6, dtype="float64", label=f"sym_defect[{n}]")
    assert float(jnp.sum(p.apply(x) * x)) > 0.0


# --------------------------------------------------------------------------------------------
# coarsen
# --------------------------------------------------------------------------------------------


def test_coarsen_halves_shape_and_keeps_rest():
    """Coarsen halves every n_d, keeps bounds, halo, kinds and sigma, and doubles h."""
    p = PoissonProblem(grid=_grid((8, 12), halo=2, upper=(2.0, 3.0)), kinds=KIND_SETS["mixed"], sigma=0.4)
    c = p.coarsen()
    assert c.grid.shape == (4, 6)
    assert c.grid.lower == p.grid.lower
    assert c.grid.upper == p.grid.upper
    assert c.grid.halo == 2
    assert c.kinds == p.kinds
    assert c.sigma == 0.4
    assert c.grid.spacing == (2.0 * p.grid.spacing[0], 2.0 * p.grid.spacing[1])


# --------------------------------------------------------------------------------------------
# jit, vmap, dtype, AD, retracing
# --------------------------------------------------------------------------------------------

METHODS = ["apply", "apply_abs"]


@pytest.mark.parametrize("name", METHODS)
@pytest.mark.parametrize("key", ["dd", "mixed"])
def test_jit_equals_eager_and_dtypes(key, name):
    """Jit agrees with eager at round-off; float32 stays float32 and float64 stays float64."""
    p = _problem(key, sigma=0.5)
    u = _rand((6, 6), 5)
    fn = getattr(p, name)
    assert_array_roundoff(jax.jit(fn)(u), fn(u), n_ops=8, dtype="float64", label=f"jit[{key}][{name}]")
    assert fn(u).dtype == jnp.float64
    assert fn(u.astype(jnp.float32)).dtype == jnp.float32
    assert p.diagonal().shape == p.grid.shape


@pytest.mark.parametrize("name", METHODS)
def test_vmap_over_batch(name):
    """Vmap over a leading batch axis equals the per-sample loop."""
    p = _problem("mixed", sigma=0.1)
    batch = _rand((3, 6, 6), 6)
    fn = getattr(p, name)
    out = jax.vmap(fn)(batch)
    assert out.shape == batch.shape
    assert_array_roundoff(out, jnp.stack([fn(b) for b in batch]), n_ops=8, dtype="float64", label=f"vmap[{name}]")


def test_diagonal_eigenvalues_dtype_and_jit():
    """Diagonal and eigenvalues are real arrays of grid shape and jit-compatible."""
    p = _problem("dd", sigma=1.0)
    for fn in (p.diagonal, p.eigenvalues):
        out = fn()
        assert out.shape == p.grid.shape
        assert jnp.issubdtype(out.dtype, jnp.floating)
        assert_array_roundoff(eqx.filter_jit(fn)(), out, n_ops=4, dtype="float64", label="jit_static")


@pytest.mark.parametrize("name", METHODS)
def test_check_grads(name):
    """Apply is linear; apply_abs is piecewise linear (smooth away from u = 0): fwd and rev gradients are exact."""
    p = _problem("mixed", n=4, sigma=0.3)
    u = _rand((4, 4), 7) + 3.0 * jnp.sign(_rand((4, 4), 8))
    fn = getattr(p, name)
    check_grads(lambda v: fn(jnp.asarray(v)), (u,), order=1, modes=["fwd", "rev"])


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    p = _problem("dd")

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(u):
        return p.apply(u)

    jr = jax.jit(run)
    jr(jnp.zeros((6, 6)))
    jr(jnp.ones((6, 6)))

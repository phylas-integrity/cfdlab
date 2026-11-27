"""P01-C08 mimetic identities of the MAC operators (contract 6.7 and section 10).

These are discrete operator identities, not CATALOG invariants: they involve no SolverEntry and so
parametrize over grid configurations instead of registry.select(...) (docs/decisions/invariants.md,
"Operator identities in tests/invariants/test_mimetic.py"). Laws: div curl = 0, curl grad = 0,
div grad = Laplacian, Laplacian symmetric negative semi-definite with constant null space
(Lipnikov, Manzini and Shashkov 2014, doi:10.1016/j.jcp.2013.07.031).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.field import make_field
from cfdlab.core.interfaces import Field
from cfdlab.fd.mac import MACLaplacian, mac_curl, mac_curl_potential, mac_divergence, mac_gradient
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff, roundoff_atol

pytestmark = pytest.mark.invariants

UPPER = (1.0, 1.5, 2.0)
SHAPES = {2: (8, 6), 3: (6, 5, 4)}
PERIODICS = {"periodic": True, "wall": False}


def _grid(ndim, wall):
    return StaggeredGrid(
        shape=SHAPES[ndim],
        lower=(0.0,) * ndim,
        upper=UPPER[:ndim],
        periodic=(not wall,) * ndim,
        halo=1,
    )


def _random(grid, location, key):
    shape = grid.measure(location).shape
    return make_field(jax.random.normal(jax.random.key(key), (*shape, 1)), grid, location, ("f",))


@pytest.mark.parametrize("wall", [False, True], ids=["periodic", "wall"])
def test_div_curl_zero(wall):
    """Identity div curl psi = 0 (2D MAC), cell-local, to round-off."""
    g = _grid(2, wall)
    psi = _random(g, "node", 0)
    h0, h1 = g.spacing
    d = mac_divergence(mac_curl_potential(psi))
    scale = 4.0 * float(jnp.max(jnp.abs(psi.data))) / (h0 * h1)
    assert_roundoff(float(jnp.max(jnp.abs(d.data))), scale=scale, n_ops=8, dtype="float64", label="div_curl_scaled")


@pytest.mark.parametrize("wall", [False, True], ids=["periodic", "wall"])
def test_curl_grad_zero(wall):
    """Identity curl grad p = 0 (2D MAC), including zero wall-face gradients and zero wall-node vorticity."""
    g = _grid(2, wall)
    p = _random(g, "cell", 1)
    h0, h1 = g.spacing
    w = mac_curl(mac_gradient(p))
    scale = 4.0 * float(jnp.max(jnp.abs(p.data))) / (h0 * h1)
    assert_roundoff(float(jnp.max(jnp.abs(w.data))), scale=scale, n_ops=8, dtype="float64", label="curl_grad")


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("wall", [False, True], ids=["periodic", "wall"])
def test_div_grad_equals_laplacian(ndim, wall):
    """Identity div grad p = L p between the composed operators and the independent direct stencil."""
    g = _grid(ndim, wall)
    p = _random(g, "cell", 2)
    dg = mac_divergence(mac_gradient(p))
    lap = MACLaplacian()(p, 0.0, None)
    scale = sum(4.0 * float(jnp.max(jnp.abs(p.data))) / h**2 for h in g.spacing)
    defect = float(jnp.max(jnp.abs(dg.data - lap.data)))
    assert_roundoff(defect, scale=scale, n_ops=2 * ndim + 4, dtype="float64", label=f"divgrad_lap_{ndim}d")


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("wall", [False, True], ids=["periodic", "wall"])
def test_laplacian_symmetric_nsd_constant_nullspace(ndim, wall):
    """Laplacian matrix is symmetric, has the analytic spectrum, one zero eigenvalue and A 1 = 0."""
    g = _grid(ndim, wall)
    shape = SHAPES[ndim]
    n = int(np.prod(shape))
    op = MACLaplacian()

    def apply(x):
        return op(Field(x.reshape((*shape, 1)), g, "cell", ("f",)), 0.0, None).data.reshape(-1)

    a = np.asarray(jax.jacfwd(apply)(jnp.zeros(n)))
    scale = float(np.max(np.abs(a)))
    assert_roundoff(float(np.max(np.abs(a - a.T))), scale=scale, n_ops=2 * ndim + 4, dtype="float64", label="lap_sym")
    ev = np.linalg.eigvalsh(0.5 * (a + a.T))
    denom = 2 if wall else 1
    axes = [
        -4.0 / h**2 * np.sin(np.pi * np.arange(m) / (denom * m)) ** 2 for h, m in zip(g.spacing, shape, strict=True)
    ]
    grid = np.add.reduce(np.meshgrid(*axes, indexing="ij"))
    expected = np.sort(grid.reshape(-1))
    lam_max = float(np.max(np.abs(expected)))
    assert_array_roundoff(np.sort(ev), expected, n_ops=n, dtype="float64", label=f"lap_spectrum_{ndim}d")
    assert_roundoff(float(np.max(ev)), scale=lam_max, n_ops=n, dtype="float64", label="lap_nsd_top_zero")
    assert -ev[-2] > 1000.0 * roundoff_atol(n, lam_max, "float64")  # exactly one eigenvalue at round-off level
    ones = np.asarray(apply(jnp.ones(n)))
    assert_roundoff(float(np.max(np.abs(ones))), scale=lam_max, n_ops=2 * ndim + 4, dtype="float64", label="lap_ones")

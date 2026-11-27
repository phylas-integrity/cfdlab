"""cfdlab.bc.weak: PenaltyDirichlet (SAT/penalty boundary residual) and boundary_node_indices (step 21)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from cfdlab.bc.weak import PenaltyDirichlet, boundary_node_indices
from cfdlab.core import field as F
from cfdlab.core.interfaces import AbstractBoundaryCondition, AbstractDomain, AbstractMesh, Field
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

DOMAINS = {
    "uniform1d": lambda: UniformGrid(shape=(5,), lower=(0.0,), upper=(1.0,), halo=1),
    "uniform2d": lambda: UniformGrid(shape=(4, 3), lower=(0.0, -1.0), upper=(2.0, 1.0), halo=1),
    "staggered2d": lambda: StaggeredGrid(
        shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(False, False), halo=1
    ),
    "stretched2d": lambda: StretchedGrid(
        shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), maps=("tanh", "uniform"), betas=(1.5, 0.0), halo=1
    ),
    "chebyshev2d": lambda: ChebyshevGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 2.0)),
    "simplex2d": lambda: structured_simplex_mesh((3, 2), (0.0, 0.0), (1.0, 1.0)),
    "simplex3d": lambda: structured_simplex_mesh((2, 2, 2), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    "quad2d": lambda: structured_quad_mesh((3, 2), (0.0, 0.0), (1.0, 1.0)),
    "quad3d": lambda: structured_quad_mesh((2, 2, 2), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
}
DOMAIN_PARAMS = [pytest.param(k, id=k) for k in DOMAINS]


def _g(x, t, params):
    """Boundary datum g = a (1 + x0) + t, one entry per field component (2)."""
    s = params["a"] * (1.0 + x[..., 0]) + t
    return jnp.stack([s, 2.0 * s], axis=-1)


def _field(domain, seed=0, dtype=jnp.float64):
    shape = F.point_shape(domain, "node")
    data = jnp.asarray(np.random.default_rng(seed).normal(size=(*shape, 2)), dtype=dtype)
    return F.make_field(data, domain, "node", ("u", "v"))


def _with_data(f, data):
    return eqx.tree_at(lambda ff: ff.data, f, data)


def _bnd_coords(domain):
    x = domain.coordinates("node")
    return x.reshape(-1, x.shape[-1])[boundary_node_indices(domain)]


# ---------- hand values and structure -----------------------------------------------------------


def test_kind_and_interface():
    """PenaltyDirichlet is a final weak-family AbstractBoundaryCondition (interface contract, section 5.3)."""
    bc = PenaltyDirichlet(value=_g, tau=2.0)
    assert isinstance(bc, AbstractBoundaryCondition)
    assert PenaltyDirichlet.kind == "weak"
    assert bc.tau == 2.0


def test_penalty_residual_hand_value():
    """SAT residual tau (u_b - g) on a 4-cell 1D grid: u = x^2, g = 1/2, tau = 3 gives (-3/2, +3/2) exactly."""
    grid = UniformGrid(shape=(4,), lower=(0.0,), upper=(1.0,), halo=1)
    f = F.from_function(grid, "node", lambda x: x**2, ("u",))
    bc = PenaltyDirichlet(value=lambda x, t, p: jnp.full_like(x, 0.5), tau=3.0)
    r = bc.residual(f, 0.0, {})
    assert r.shape == (2,)
    assert_array_roundoff(r, [-1.5, 1.5], n_ops=3, dtype="float64", label="penalty_hand_1d")


@pytest.mark.parametrize("name", DOMAIN_PARAMS)
def test_penalty_residual_zero_on_exact_data(name):
    """Penalty/SAT consistency (Carpenter, Gottlieb, Abarbanel 1994): u_b = g(x_b) gives zero residual."""
    domain = DOMAINS[name]()
    params = {"a": 0.7}
    f = F.from_function(domain, "node", lambda x: _g(x, 0.3, params), ("u", "v"))
    bc = PenaltyDirichlet(value=_g, tau=5.0)
    r = bc.residual(f, 0.3, params)
    n_bnd = boundary_node_indices(domain).shape[0]
    assert r.shape == (2 * n_bnd,)
    scale = 5.0 * float(jnp.max(jnp.abs(f.data)))
    assert_roundoff(float(jnp.max(jnp.abs(r))), scale=scale, n_ops=3, dtype="float64", label=f"penalty_zero_{name}")


@pytest.mark.parametrize("name", DOMAIN_PARAMS)
def test_penalty_residual_matches_formula(name):
    """Residual r = tau (u_b - g(x_b)) flattened row-major over (boundary node, component), checked against NumPy."""
    domain = DOMAINS[name]()
    params = {"a": -0.4}
    f = _field(domain)
    bc = PenaltyDirichlet(value=_g, tau=2.5)
    idx = np.asarray(boundary_node_indices(domain))
    u_b = np.asarray(f.data).reshape(-1, 2)[idx]
    g = np.asarray(_g(jnp.asarray(_bnd_coords(domain)), 0.1, params))
    expected = (2.5 * (u_b - g)).reshape(-1)
    assert_array_roundoff(
        bc.residual(f, 0.1, params), expected, n_ops=4, dtype="float64", label=f"penalty_formula_{name}"
    )


def test_penalty_residual_linear():
    """Residual is affine in u: r(a u1 + (1 - a) u2) = a r(u1) + (1 - a) r(u2) (linearity of the SAT term)."""
    domain = DOMAINS["uniform2d"]()
    params = {"a": 0.3}
    bc = PenaltyDirichlet(value=_g, tau=1.7)
    f1, f2 = _field(domain, 1), _field(domain, 2)

    @jax.jit
    def res(data):
        return bc.residual(_with_data(f1, data), 0.2, params)

    r1, r2 = res(f1.data), res(f2.data)

    @given(a=st.floats(-3.0, 3.0))
    def check(a):
        mix = res(a * f1.data + (1.0 - a) * f2.data)
        ref = a * r1 + (1.0 - a) * r2
        scale = float(jnp.max(jnp.abs(r1)) + jnp.max(jnp.abs(r2))) * (1.0 + abs(a))
        assert_roundoff(
            float(jnp.max(jnp.abs(mix - ref))), scale=scale, n_ops=6, dtype="float64", label="penalty_linear"
        )

    check()


def test_pad_raises_for_weak():
    """Weak family implements residual only: pad raises NotImplementedError by design (interface contract)."""
    domain = DOMAINS["uniform2d"]()
    bc = PenaltyDirichlet(value=_g, tau=1.0)
    with pytest.raises(NotImplementedError):
        bc.pad(_field(domain), 0.0, {"a": 0.0})


@pytest.mark.parametrize("tau", [0.0, -1.0, float("nan")])
def test_invalid_tau_raises(tau):
    """Penalty weight must be > 0 (SAT/Nitsche coercivity); ValueError names the offending value."""
    with pytest.raises(ValueError, match=str(tau)):
        PenaltyDirichlet(value=_g, tau=tau)


def test_invalid_location_and_shape_raise():
    """Static validation: non-node fields and wrong datum shapes raise ValueError."""
    grid = DOMAINS["uniform2d"]()
    cell = F.from_function(grid, "cell", lambda x: jnp.stack([x[..., 0], x[..., 1]], -1), ("u", "v"))
    bc = PenaltyDirichlet(value=_g, tau=1.0)
    with pytest.raises(ValueError, match="node"):
        bc.residual(cell, 0.0, {"a": 0.0})
    bad = PenaltyDirichlet(value=lambda x, t, p: x[..., :1], tau=1.0)
    with pytest.raises(ValueError, match="shape"):
        bad.residual(_field(grid), 0.0, {})


# ---------- boundary_node_indices ----------------------------------------------------------------


def test_boundary_node_indices_hand_values():
    """Flat row-major indices: 1D gives (0, n); 3 x 2 cells -> 4 x 3 nodes, interior nodes flat 4 and 7."""
    g1 = UniformGrid(shape=(5,), lower=(0.0,), upper=(1.0,), halo=1)
    assert np.asarray(boundary_node_indices(g1)).tolist() == [0, 5]
    g2 = UniformGrid(shape=(3, 2), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    assert np.asarray(boundary_node_indices(g2)).tolist() == [0, 1, 2, 3, 5, 6, 8, 9, 10, 11]


@pytest.mark.parametrize("name", DOMAIN_PARAMS)
def test_boundary_node_indices_geometry(name):
    """Nodes are unique, sorted and exactly those on the box boundary; meshes agree with boundary_nodes."""
    domain = DOMAINS[name]()
    idx = np.asarray(boundary_node_indices(domain))
    assert idx.ndim == 1
    assert np.all(np.diff(idx) > 0)
    x = np.asarray(domain.coordinates("node"))
    x = x.reshape(-1, x.shape[-1])
    lo, hi = x.min(axis=0), x.max(axis=0)
    on_box = np.any((np.abs(x - lo) < 1e-12) | (np.abs(x - hi) < 1e-12), axis=1)
    assert idx.tolist() == np.nonzero(on_box)[0].tolist()
    if isinstance(domain, AbstractMesh):
        assert idx.tolist() == np.asarray(domain.boundary_nodes()).tolist()


def test_boundary_node_indices_periodic_axis():
    """Periodic axes have no boundary nodes: periodic in x keeps only the y walls (j = 0, 3 per x-node)."""
    g = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    assert np.asarray(boundary_node_indices(g)).tolist() == [0, 3, 4, 7, 8, 11, 12, 15]
    full = StaggeredGrid(shape=(4, 3), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)
    assert boundary_node_indices(full).shape == (0,)


def test_boundary_node_indices_unsupported_raises():
    """Domains that are neither grids nor simplex/quad meshes raise ValueError naming the type."""

    class Weird(AbstractDomain):
        ndim: int = eqx.field(static=True, default=2)

        def coordinates(self, location):
            return jnp.zeros((3, 2))

        def measure(self, location):
            return jnp.ones(3)

    with pytest.raises(ValueError, match="Weird"):
        boundary_node_indices(Weird())


# ---------- JAX behavior --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["uniform2d", "simplex2d", "quad2d"])
def test_jit_vmap_eager_agree(name):
    """jit, vmap over a batch of fields and eager evaluation agree (JAX transformation consistency)."""
    domain = DOMAINS[name]()
    params = {"a": 0.9}
    bc = PenaltyDirichlet(value=_g, tau=1.3)
    f = _field(domain)
    eager = bc.residual(f, 0.5, params)
    jitted = jax.jit(lambda d: bc.residual(_with_data(f, d), 0.5, params))(f.data)  # mesh closed over: static
    assert_array_roundoff(jitted, eager, n_ops=4, dtype="float64", label=f"jit_eager_{name}")
    batch = jnp.stack([f.data, 2.0 * f.data, -f.data])
    out = jax.vmap(lambda d: bc.residual(_with_data(f, d), 0.5, params))(batch)
    assert out.shape == (3, eager.shape[0])
    for i in range(3):
        ref = bc.residual(_with_data(f, batch[i]), 0.5, params)
        assert_array_roundoff(out[i], ref, n_ops=4, dtype="float64", label=f"vmap_{name}_{i}")


def test_float32_preserved():
    """Dtype-generic code: a float32 field gives a float32 residual."""
    domain = DOMAINS["uniform2d"]()
    f = _field(domain, dtype=jnp.float32)
    bc = PenaltyDirichlet(value=lambda x, t, p: jnp.zeros_like(x), tau=2.0)
    assert bc.residual(f, 0.0, {}).dtype == jnp.float32


def test_check_grads_residual():
    """Residual is differentiable (forward and reverse, order 2) w.r.t. field data, t and a boundary-data parameter."""
    domain = DOMAINS["simplex2d"]()
    f = _field(domain)
    bc = PenaltyDirichlet(value=_g, tau=1.1)

    @jax.jit
    def fn(data, t, a):
        return bc.residual(_with_data(f, data), t, {"a": a})

    check_grads(fn, (f.data, 0.3, 0.8), order=2, modes=["fwd", "rev"])
    dr_da = jax.jacfwd(fn, argnums=2)(f.data, 0.3, 0.8)
    xb = np.asarray(_bnd_coords(domain))
    expected = (-1.1 * np.stack([1.0 + xb[:, 0], 2.0 * (1.0 + xb[:, 0])], axis=-1)).reshape(-1)
    assert_array_roundoff(dr_da, expected, n_ops=4, dtype="float64", label="dres_da")


def test_no_retracing():
    """Repeated jitted calls with the same Field structure trace once (eqx.debug.assert_max_traces)."""
    domain = DOMAINS["uniform2d"]()
    bc = PenaltyDirichlet(value=_g, tau=1.0)

    @eqx.debug.assert_max_traces(max_traces=1)
    def body(f: Field, t):
        return bc.residual(f, t, {"a": 0.5})

    step = jax.jit(body)
    for s in range(3):
        step(_field(domain, s), 0.1 * s)

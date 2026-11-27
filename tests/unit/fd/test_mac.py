"""cfdlab.fd.mac: MAC mimetic operators (Harlow and Welch 1965, doi:10.1063/1.1761178; contract 6.7)."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.field import from_function, make_field
from cfdlab.core.interfaces import AbstractOperator, Field
from cfdlab.fd.mac import MACLaplacian, mac_curl, mac_curl_potential, mac_divergence, mac_gradient
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit
RNG = np.random.default_rng(20260114)


def _g(shape, periodic, upper=None):
    upper = tuple(float(n) for n in shape) if upper is None else upper  # h = 1 by default
    return StaggeredGrid(shape=shape, lower=(0.0,) * len(shape), upper=upper, periodic=periodic, halo=1)


def _cell(g, data):
    return make_field(jnp.asarray(data, dtype=jnp.float64)[..., None], g, "cell", ("p",))


def test_gradient_hand_values_wall_and_periodic():
    """Hand-computed (p_i - p_{i-1})/h: zero wall faces (Neumann) and the periodic seam face (contract 6.7)."""
    (gx,) = mac_gradient(_cell(_g((3,), (False,)), [1.0, 4.0, 9.0]))
    assert gx.location == "face0"
    assert_array_roundoff(gx.data[:, 0], [0.0, 3.0, 5.0, 0.0], n_ops=2, dtype="float64", label="grad_wall_hand")
    (gx,) = mac_gradient(_cell(_g((4,), (True,)), [1.0, 4.0, 9.0, 16.0]))
    assert_array_roundoff(gx.data[:, 0], [-15.0, 3.0, 5.0, 7.0], n_ops=2, dtype="float64", label="grad_per_hand")


def test_divergence_and_laplacian_hand_values():
    """Hand values: div of wall faces [0,1,3,0] is [1,2,-3]; the direct Laplacian of [1,4,9] is [3,2,-5]."""
    g = _g((3,), (False,))
    u = make_field(jnp.asarray([0.0, 1.0, 3.0, 0.0])[:, None], g, "face0", ("u",))
    d = mac_divergence((u,))
    assert d.location == "cell"
    assert_array_roundoff(d.data[:, 0], [1.0, 2.0, -3.0], n_ops=2, dtype="float64", label="div_hand")
    lap = MACLaplacian()(_cell(g, [1.0, 4.0, 9.0]), 0.0, None)
    assert_array_roundoff(lap.data[:, 0], [3.0, 2.0, -5.0], n_ops=4, dtype="float64", label="lap_hand")


def test_curl_and_potential_hand_values():
    """Hand values: psi = 2i + 3j gives u = 3, v = -2; vorticity 2 at the one interior node, zero on wall nodes."""
    g = _g((2, 2), (False, False))
    ij = np.add.outer(2.0 * np.arange(3), 3.0 * np.arange(3))
    u, v = mac_curl_potential(make_field(jnp.asarray(ij)[..., None], g, "node", ("psi",)))
    assert (u.location, v.location) == ("face0", "face1")
    assert u.data.shape == (3, 2, 1)
    assert v.data.shape == (2, 3, 1)
    assert_array_roundoff(u.data, np.full((3, 2, 1), 3.0), n_ops=2, dtype="float64", label="potential_u")
    assert_array_roundoff(v.data, np.full((2, 3, 1), -2.0), n_ops=2, dtype="float64", label="potential_v")
    uu = np.zeros((3, 2, 1))
    vv = np.zeros((2, 3, 1))
    uu[1, 0, 0], uu[1, 1, 0], vv[0, 1, 0], vv[1, 1, 0] = 1.0, 4.0, 2.0, 7.0
    fu = make_field(jnp.asarray(uu), g, "face0", ("u",))
    fv = make_field(jnp.asarray(vv), g, "face1", ("v",))
    om = mac_curl((fu, fv))
    expect = np.zeros((3, 3))
    expect[1, 1] = (7.0 - 2.0) - (4.0 - 1.0)
    assert_array_roundoff(om.data[..., 0], expect, n_ops=4, dtype="float64", label="curl_hand")


@pytest.mark.parametrize("periodic", [(True, True), (False, True), (False, False)])
def test_output_locations_and_shapes(periodic):
    """Operators land on the contract locations with the grid's point counts (2D, mixed periodicity)."""
    g = _g((6, 5), periodic, upper=(3.0, 2.0))
    grads = mac_gradient(_cell(g, RNG.standard_normal((6, 5))))
    for d, f in enumerate(grads):
        assert f.location == f"face{d}"
        assert f.data.shape[:-1] == g.measure(f"face{d}").shape
    assert mac_divergence(grads).data.shape[:-1] == (6, 5)
    psi = make_field(jnp.zeros((*g.measure("node").shape, 1)), g, "node", ("psi",))
    assert mac_curl(mac_curl_potential(psi)).data.shape[:-1] == g.measure("node").shape


def test_wall_faces_of_gradient_are_zero():
    """No-penetration walls: gradient on boundary faces is exactly zero (homogeneous Neumann), 2D and 3D."""
    for shape in [(5, 4), (4, 3, 3)]:
        g = _g(shape, (False,) * len(shape))
        for d, f in enumerate(mac_gradient(_cell(g, RNG.standard_normal(shape)))):
            a = np.asarray(f.data)
            assert np.all(np.take(a, [0, -1], axis=d) == 0.0)
            assert np.any(np.take(a, [1], axis=d) != 0.0)


def test_second_order_gradient_and_laplacian():
    """Taylor expansion: face gradient and cell Laplacian of a smooth periodic field converge at order 2."""
    hs, eg, el = [], [], []

    def fn(x):
        return jnp.sin(2 * jnp.pi * x[..., 0:1]) * jnp.cos(2 * jnp.pi * x[..., 1:2])

    for n in (8, 16, 32, 64):
        g = _g((n, n), (True, True), upper=(1.0, 1.0))
        p = from_function(g, "cell", fn, ("p",))
        xf = g.coordinates("face0")
        exact = 2 * jnp.pi * jnp.cos(2 * jnp.pi * xf[..., 0]) * jnp.cos(2 * jnp.pi * xf[..., 1])
        eg.append(float(jnp.max(jnp.abs(mac_gradient(p)[0].data[..., 0] - exact))))
        lap = MACLaplacian()(p, 0.0, None)
        el.append(float(jnp.max(jnp.abs(lap.data + 8 * jnp.pi**2 * p.data))))
        hs.append(1.0 / n)
    for errs, name in ((eg, "mac_gradient_order"), (el, "mac_laplacian_order")):
        assert_convergence_order(hs, errs, expected=2.0, reference_abs=8 * np.pi**2, label=name)


def test_divergence_volume_sum_zero_periodic():
    """Discrete divergence theorem on a periodic grid: sum_c V_c div u = 0 (telescoping seams)."""
    g = _g((6, 5), (True, True), upper=(3.0, 2.0))
    u = tuple(
        make_field(jnp.asarray(RNG.standard_normal((*g.measure(f"face{d}").shape, 1))), g, f"face{d}", ("u",))
        for d in range(2)
    )
    div = np.asarray(mac_divergence(u).data[..., 0])
    v = np.asarray(g.measure("cell"))
    assert_roundoff(
        float(np.sum(v * div)), scale=float(np.sum(v * np.abs(div))), n_ops=34, dtype="float64", label="div_sum_per"
    )


def test_laplacian_class_form():
    """MACLaplacian implements AbstractOperator with the measured init=False defaults order 2, width 3."""
    op = MACLaplacian()
    assert isinstance(op, AbstractOperator)
    assert (op.order, op.stencil_width) == (2, 3)
    assert [f.name for f in dataclasses.fields(op) if f.init] == []


def test_invalid_inputs_raise():
    """Invalid static configuration raises ValueError: 3D curl, wrong location, wrong grid, wrong arity."""
    g3 = _g((3, 3, 3), (True, True, True))
    g2 = _g((4, 4), (True, True))
    p = _cell(g2, np.zeros((4, 4)))
    z3 = jnp.zeros((3, 3, 3, 1))
    with pytest.raises(ValueError, match="2D only"):
        mac_curl_potential(Field(z3, g3, "node", ("psi",)))
    with pytest.raises(ValueError, match="2D only"):
        mac_curl((Field(z3, g3, "face0", ("u",)), Field(z3, g3, "face1", ("v",))))
    with pytest.raises(ValueError, match="cell"):
        mac_gradient(mac_gradient(p)[0])
    with pytest.raises(ValueError, match="expected 2"):
        mac_divergence(mac_gradient(p)[:1])
    with pytest.raises(ValueError, match="must live at"):
        mac_divergence(mac_gradient(p)[::-1])
    with pytest.raises(ValueError, match="cell"):
        MACLaplacian()(mac_gradient(p)[0], 0.0, None)
    ug = UniformGrid(shape=(4, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    with pytest.raises(ValueError, match="StaggeredGrid"):
        mac_gradient(Field(jnp.zeros((4, 4, 1)), ug, "cell", ("p",)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jit_vmap_dtype(dtype):
    """Jit equals eager, vmap adds a batch axis, and float32 stays float32 through every operator."""
    g = _g((6, 5), (False, True), upper=(3.0, 2.0))
    batch = jnp.asarray(RNG.standard_normal((3, 6, 5, 1)), dtype=dtype)
    tag = str(np.dtype(dtype))

    def run(a):
        p = Field(a, g, "cell", ("p",))
        return mac_divergence(mac_gradient(p)).data, MACLaplacian()(p, 0.0, None).data

    eager = run(batch[0])
    jitted = jax.jit(run)(batch[0])
    vm = jax.vmap(run)(batch)
    assert eager[0].dtype == dtype
    assert eager[1].dtype == dtype
    assert vm[0].shape == (3, 6, 5, 1)
    for k in range(2):
        assert_array_roundoff(jitted[k], eager[k], n_ops=8, dtype=tag, label=f"mac_jit_{tag}_{k}")
        assert_array_roundoff(vm[k][0], eager[k], n_ops=8, dtype=tag, label=f"mac_vmap_{tag}_{k}")
    gw = _g((6, 5), (False, False))
    psi = Field(jnp.ones((7, 6, 1), dtype=dtype), gw, "node", ("psi",))
    assert mac_curl(mac_curl_potential(psi)).data.dtype == dtype


def test_check_grads_and_no_retrace():
    """The operators are linear: check_grads passes to order 2 (fwd, rev) and jitted calls trace once."""
    g = _g((5, 4), (False, True), upper=(2.5, 2.0))
    a = jnp.asarray(RNG.standard_normal((5, 4, 1)))

    def f(x):
        p = Field(jnp.asarray(x), g, "cell", ("p",))
        return mac_divergence(mac_gradient(p)).data + MACLaplacian()(p, 0.0, None).data

    check_grads(f, (a,), order=2, modes=("fwd", "rev"))
    gn = _g((5, 4), (True, True))

    @eqx.debug.assert_max_traces(max_traces=1)
    def h(x):
        return MACLaplacian()(Field(x, gn, "cell", ("p",)), 0.0, None).data

    jh = jax.jit(h)
    jh(jnp.zeros((5, 4, 1)))
    jh(jnp.ones((5, 4, 1)))


def test_empty_and_multicomponent_inputs_raise():
    """mac_divergence rejects an empty tuple and a multi-component face field with ValueError."""
    with pytest.raises(ValueError, match="empty tuple"):
        mac_divergence(())
    g = _g((4, 4), (True, True))
    u0 = Field(jnp.zeros((4, 4, 2)), g, "face0", ("a", "b"))
    u1 = Field(jnp.zeros((4, 4, 1)), g, "face1", ("v",))
    with pytest.raises(ValueError, match="one component"):
        mac_divergence((u0, u1))


def test_curl_and_potential_reject_wrong_location_or_components():
    """mac_curl_potential and mac_curl raise ValueError for a wrong location or several components."""
    g = _g((4, 4), (True, True))
    u = Field(jnp.zeros((4, 4, 1)), g, "face0", ("u",))
    v = Field(jnp.zeros((4, 4, 1)), g, "face1", ("v",))
    with pytest.raises(ValueError, match="single-component field at 'node'"):
        mac_curl_potential(Field(jnp.zeros((4, 4, 1)), g, "cell", ("psi",)))
    with pytest.raises(ValueError, match="single-component field at 'node'"):
        mac_curl_potential(Field(jnp.zeros((4, 4, 2)), g, "node", ("a", "b")))
    with pytest.raises(ValueError, match="same grid"):
        mac_curl((v, u))
    with pytest.raises(ValueError, match="single-component"):
        mac_curl((Field(jnp.zeros((4, 4, 2)), g, "face0", ("a", "b")), v))
    with pytest.raises(ValueError, match="single-component"):
        mac_curl((u, Field(jnp.zeros((4, 4, 2)), g, "face1", ("a", "b"))))

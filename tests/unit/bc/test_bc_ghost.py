"""cfdlab.bc.ghost: ghost-cell boundary conditions (criterion P01-C03, contract sections 5.1 and 5.2).

Sections: helpers, hand values and padding layout, closures (polynomial exactness and tightness),
wall flux invariants, periodic shift invariance, boundary data (time and parameters), convective
outflow order, corners, validation, jit/vmap/dtype/AD. Step 14 appends the MAC divergence test at the end.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads
from jaxtyping import Array, Float, Int

from cfdlab.bc.ghost import (
    ConvectiveOutflow,
    Dirichlet,
    Extrapolate,
    GhostBC,
    Inflow,
    Neumann,
    NoSlip,
    Periodic,
    boundary_face_normal_derivative,
    boundary_face_values,
    convective_outflow_rate,
    interior,
)
from cfdlab.core.field import make_field
from cfdlab.core.interfaces import AbstractMesh, Field, Location
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.weights import staggered_weights
from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_roundoff,
    roundoff_atol,
)

pytestmark = pytest.mark.unit

ORDERS = [2, 4, 6]
RNG = np.random.default_rng(20260110)
# coefficients in [-1, 1] on a 1e-3 lattice: no subnormal draws (XLA flushes them, which says nothing about the closure)
COEFF = st.integers(-1000, 1000).map(lambda k: k / 1000.0)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _zero(x, t, params):
    """Boundary datum zero (one component)."""
    return jnp.zeros((*x.shape[:-1], 1), dtype=x.dtype)


def _const(v):
    """Return boundary data equal to the constant ``v`` (one component)."""

    def fn(x, t, params):
        return jnp.full((*x.shape[:-1], 1), v, dtype=x.dtype)

    return fn


def _param(key):
    """Return boundary data read from ``params[key]`` (one component)."""

    def fn(x, t, params):
        return jnp.full((*x.shape[:-1], 1), params[key], dtype=x.dtype)

    return fn


def _linear_datum(x, t, params):
    """Boundary datum 2 x + 3 y."""
    return 2.0 * x[..., 0:1] + 3.0 * x[..., 1:2]


def _inflow_profile(x, t, params):
    """Inflow profile a sin(3 x + y) + t."""
    return params["a"] * jnp.sin(3.0 * x[..., 0:1] + x[..., 1:2]) + t


def _field(data, grid, ncomp=None):
    names = tuple(f"c{i}" for i in range(data.shape[-1]))
    return make_field(jnp.asarray(data), grid, "cell", names)


def _uniform(shape, halo, upper=None):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return UniformGrid(shape=shape, lower=tuple(0.0 for _ in shape), upper=upper, halo=halo)


def _stretched(n, halo):
    return StretchedGrid(shape=(n,), lower=(0.0,), upper=(1.0,), maps=("tanh",), betas=(1.5,), halo=halo)


def _bc1(low, high, order):
    return GhostBC(rules=((low, high),), order=order)


def _all_rules():
    """One representative (low, high) pair per rule family for a scalar field."""
    flux = _const(0.3)
    val = _const(0.7)
    return {
        "periodic": (Periodic(), Periodic()),
        "dirichlet": (Dirichlet(value=val), Dirichlet(value=_zero)),
        "neumann": (Neumann(flux=flux), Neumann(flux=_zero)),
        "noslip": (NoSlip(wall_velocity=(0.0,)), NoSlip(wall_velocity=(0.5,))),
        "inflow": (Inflow(profile=val), ConvectiveOutflow(speed=1.5)),
        "outflow": (ConvectiveOutflow(speed=0.5), Inflow(profile=_zero)),
    }


def _poly(coeffs, xi):
    return sum(c * xi**k for k, c in enumerate(coeffs))


def _dpoly(coeffs, xi):
    return sum(k * c * xi ** (k - 1) for k, c in enumerate(coeffs) if k > 0)


def _ext_xi(n, halo):
    """Return computational cell-center coordinates of the padded 1D axis."""
    return (np.arange(-halo, n + halo) + 0.5) / n


class _ToyMesh(AbstractMesh):
    """Synthetic mesh used only to check the domain allowlist."""

    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]
    ndim: int = eqx.field(static=True)

    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]:
        return self.nodes

    def measure(self, location: Location) -> Float[Array, "*pts"]:
        return jnp.ones(self.nodes.shape[0], dtype=self.nodes.dtype)


# --------------------------------------------------------------------------------------------
# hand values and padding layout
# --------------------------------------------------------------------------------------------


def test_periodic_hand_values():
    """Periodic wrap of [1,2,3,4] with halo 2 is [3,4,1,2,3,4,1,2] (exact periodic extension)."""
    g = _uniform((4,), 2)
    f = _field(jnp.asarray([[1.0], [2.0], [3.0], [4.0]]), g)
    p = _bc1(Periodic(), Periodic(), 2).pad(f, 0.0, None)
    assert p.shape == (8, 1)
    np.testing.assert_array_equal(np.asarray(p[:, 0]), [3, 4, 1, 2, 3, 4, 1, 2])


def test_dirichlet_order2_hand_values():
    """Linear closure P(0)=g, P(1/2)=u0 gives ghost 2g - u0 on both sides; face value is exactly g (Dirichlet)."""
    g = _uniform((4,), 1)
    f = _field(jnp.asarray([[1.0], [2.0], [3.0], [4.0]]), g)
    v0 = _const(0.0)
    v10 = _const(10.0)
    bc = _bc1(Dirichlet(value=v0), Dirichlet(value=v10), 2)
    p = bc.pad(f, 0.0, None)
    assert_array_roundoff(p[:, 0], [-1.0, 1.0, 2.0, 3.0, 4.0, 16.0], n_ops=2, dtype="float64", label="dir2_hand")
    low = boundary_face_values(bc, p, g, 0, "low")
    high = boundary_face_values(bc, p, g, 0, "high")
    assert_array_roundoff(low, [0.0], n_ops=2, dtype="float64", label="dir2_face_low")
    assert_array_roundoff(high, [10.0], n_ops=2, dtype="float64", label="dir2_face_high")


def test_neumann_order2_zero_flux_is_mirror():
    """Quadratic closure with P'(0)=0 and p=2 gives ghost = u0 (hand solution a + b s^2)."""
    g = _uniform((4,), 1)
    f = _field(jnp.asarray([[1.0], [2.5], [3.0], [7.0]]), g)
    p = _bc1(Neumann(flux=_zero), Neumann(flux=_zero), 2).pad(f, 0.0, None)
    assert_array_roundoff(p[0, 0], 1.0, n_ops=3, dtype="float64", label="neu2_low")
    assert_array_roundoff(p[-1, 0], 7.0, n_ops=3, dtype="float64", label="neu2_high")


def test_convective_outflow_order2_extrapolation_weights():
    """Quadratic extrapolation to s=-1/2 from u0,u1,u2 has Lagrange weights (3, -3, 1)."""
    g = _uniform((4,), 1)
    u = np.asarray([1.0, 2.0, 5.0, 7.0])
    f = _field(jnp.asarray(u)[:, None], g)
    p = _bc1(ConvectiveOutflow(speed=1.0), ConvectiveOutflow(speed=1.0), 2).pad(f, 0.0, None)
    assert_array_roundoff(p[0, 0], 3 * u[0] - 3 * u[1] + u[2], n_ops=3, dtype="float64", label="conv2_low")
    assert_array_roundoff(p[-1, 0], 3 * u[3] - 3 * u[2] + u[1], n_ops=3, dtype="float64", label="conv2_high")


def test_interior_slices_every_grid_axis_and_keeps_components():
    """Interior removes `halo` layers from the leading `ndim` axes only."""
    padded = jnp.arange(7 * 8 * 2.0).reshape(7, 8, 2)
    out = interior(padded, 1, 2)
    assert out.shape == (5, 6, 2)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(padded[1:-1, 1:-1]))
    assert interior(padded, 0, 2).shape == padded.shape


@pytest.mark.parametrize("name", list(_all_rules()))
@pytest.mark.parametrize("order", ORDERS)
def test_ghost_fill_idempotent(name, order):
    """Ghost fill is idempotent: pad(make_field(interior(pad f))) == pad f and interior(pad f) == f (all rules)."""
    g = _uniform((9, 7), 3)
    low, high = _all_rules()[name]
    bc = GhostBC(rules=((low, high), (Periodic(), Periodic())), order=order)
    f = _field(RNG.standard_normal((9, 7, 1)), g)
    p1 = bc.pad(f, 0.2, None)
    assert p1.shape == (15, 13, 1)
    inner = interior(p1, 3, 2)
    assert_array_roundoff(inner, f.data, n_ops=1, dtype="float64", label=f"interior_{name}_{order}")
    p2 = bc.pad(make_field(inner, g, "cell", f.names), 0.2, None)
    assert_array_roundoff(p2, p1, n_ops=1, dtype="float64", label=f"idempotent_{name}_{order}")


def test_pad_axes_order_and_corner_layout_2d():
    """Axes are padded in order 0, 1: axis-1 ghost slabs span the already padded extent of axis 0 (corners filled)."""
    g = _uniform((4, 4), 1)
    f = _field(jnp.arange(16.0).reshape(4, 4, 1), g)
    bc = GhostBC(rules=((Periodic(), Periodic()), (Neumann(flux=_zero), Neumann(flux=_zero))), order=2)
    p = bc.pad(f, 0.0, None)
    # zero-flux p=2 ghost equals the first interior cell of the padded axis-0 extent, so the corner
    # equals the axis-0 periodic ghost of that row
    assert_array_roundoff(p[0, 0, 0], f.data[3, 0, 0], n_ops=3, dtype="float64", label="corner_value")
    assert_array_roundoff(p[1:-1, 1:-1], f.data, n_ops=1, dtype="float64", label="interior_2d")


def test_pad_feeds_central_difference_apply_padded():
    """Pad output (halo on every axis) feeds CentralDifference.apply_padded; a linear field has an exact derivative."""
    for order in ORDERS:
        halo = order // 2
        g = _uniform((10, 9), halo, upper=(2.0, 3.0))
        x = g.coordinates("cell")
        lin = _linear_datum
        f = _field((2.0 * x[..., 0] + 3.0 * x[..., 1])[..., None], g)
        flux0 = _const(2.0)
        flux1 = _const(3.0)
        bc = GhostBC(
            rules=((Dirichlet(value=lin), Neumann(flux=flux0)), (Dirichlet(value=lin), Neumann(flux=flux1))),
            order=order,
        )
        padded = jax.jit(lambda a, bc=bc, g=g, f=f: bc.pad(Field(a, g, "cell", f.names), 0.0, None))(f.data)
        assert padded.shape == (10 + 2 * halo, 9 + 2 * halo, 1)
        du = CentralDifference(order=order, axis=0).apply_padded(padded, g)
        dv = CentralDifference(order=order, axis=1).apply_padded(padded, g)
        assert du.shape == (10, 9, 1)
        umax = float(jnp.max(jnp.abs(padded)))
        for out, ref, h, tag in ((du, 2.0, g.spacing[0], "dx"), (dv, 3.0, g.spacing[1], "dy")):
            defect = float(jnp.max(jnp.abs(out - ref)))
            assert_roundoff(defect, scale=umax / h, n_ops=order + 8, dtype="float64", label=f"{tag}_linear_{order}")


# --------------------------------------------------------------------------------------------
# closures: polynomial exactness and tightness
# --------------------------------------------------------------------------------------------


def _closure_weights_np(rule_kind, p, j):
    """Independent float weights of ghost j on (datum, u_0, ...) from a Vandermonde solve (scale bookkeeping only)."""
    sg = -(j + 0.5)
    if rule_kind == "dirichlet":
        nodes = np.array([0.0] + [k + 0.5 for k in range(p - 1)])
        a = np.vander(nodes, p, increasing=True)
        return np.linalg.solve(a.T, sg ** np.arange(p))
    nodes = np.array([k + 0.5 for k in range(p)])
    a = np.vstack([np.eye(1, p + 1, 1), np.vander(nodes, p + 1, increasing=True)])
    return np.linalg.solve(a.T, sg ** np.arange(p + 1))


def _lebesgue_scale(rule_kind, p, halo, n, coeffs, exact):
    """Scale of the closure round-off: max over walls and ghosts of sum_i |w_i| |v_i| (the summed terms)."""
    best = 0.0
    for side in ("low", "high"):
        x_wall = 0.0 if side == "low" else 1.0
        u = exact[halo : halo + p] if side == "low" else exact[::-1][halo : halo + p]
        datum = _poly(coeffs, x_wall) if rule_kind == "dirichlet" else _dpoly(coeffs, x_wall) / n
        vals = np.abs(np.concatenate([[datum], u[: p - 1 if rule_kind == "dirichlet" else p]]))
        for j in range(halo):
            best = max(best, float(np.sum(np.abs(_closure_weights_np(rule_kind, p, j)) * vals)))
    return best


@functools.cache
def _closure_runner(grid_kind, n, p, rule_kind):
    """Jitted fill with boundary data passed through params, so Hypothesis examples reuse one trace."""
    halo = p // 2
    grid = _uniform((n,), halo) if grid_kind == "uniform" else _stretched(n, halo)
    lo = _param("lo")
    hi = _param("hi")
    if rule_kind == "dirichlet":
        bc = _bc1(Dirichlet(value=lo), Dirichlet(value=hi), p)
    else:
        bc = _bc1(Neumann(flux=lo), Neumann(flux=hi), p)
    if grid_kind == "uniform":
        jlo = jhi = 1.0
    else:
        jac = grid.jacobian("face0")[:, 0]
        jlo, jhi = float(jac[0]), float(jac[-1])
    run = jax.jit(lambda a, prm: bc.pad(Field(a, grid, "cell", ("u",)), 0.0, prm))
    return run, (jlo, jhi), halo


def _closure_check(grid_kind, p, rule_kind, coeffs, label):
    """Pad polynomial data in the computational coordinate xi; return (max ghost error, scale)."""
    n = 8
    run, (jlo, jhi), halo = _closure_runner(grid_kind, n, p, rule_kind)
    exact = _poly(coeffs, _ext_xi(n, halo))
    if rule_kind == "dirichlet":
        prm = {"lo": float(_poly(coeffs, 0.0)), "hi": float(_poly(coeffs, 1.0))}
    else:
        prm = {"lo": -float(_dpoly(coeffs, 0.0)) / jlo, "hi": float(_dpoly(coeffs, 1.0)) / jhi}
    padded = run(jnp.asarray(exact[halo:-halo])[:, None], prm)
    err = float(np.max(np.abs(np.asarray(padded[:, 0]) - exact)))
    return err, _lebesgue_scale(rule_kind, p, halo, n, coeffs, exact)


@pytest.mark.parametrize("grid_kind", ["uniform", "stretched"])
@pytest.mark.parametrize("p", ORDERS)
@given(data=st.data())
def test_dirichlet_ghosts_exact_for_polynomials(grid_kind, p, data):
    """Dirichlet-type ghosts reproduce every polynomial of degree <= p-1 (Lagrange extrapolation, contract 5.2)."""
    coeffs = data.draw(st.lists(COEFF, min_size=p, max_size=p))
    err, scale = _closure_check(grid_kind, p, "dirichlet", coeffs, "dirichlet_poly")
    assert_roundoff(err, scale=scale, n_ops=p + 1, dtype="float64", label=f"dirichlet_poly_{grid_kind}_{p}")


@pytest.mark.parametrize("grid_kind", ["uniform", "stretched"])
@pytest.mark.parametrize("p", ORDERS)
@given(data=st.data())
def test_neumann_ghosts_exact_for_polynomials(grid_kind, p, data):
    """Neumann ghosts reproduce every polynomial of degree <= p (Hermite-type closure, contract 5.2)."""
    coeffs = data.draw(st.lists(COEFF, min_size=p + 1, max_size=p + 1))
    err, scale = _closure_check(grid_kind, p, "neumann", coeffs, "neumann_poly")
    assert_roundoff(err, scale=scale, n_ops=p + 1, dtype="float64", label=f"neumann_poly_{grid_kind}_{p}")


@pytest.mark.parametrize("p", ORDERS)
@pytest.mark.parametrize("rule", ["dirichlet", "neumann"])
def test_closure_degree_is_tight(p, rule):
    """Closure degree is tight: x^p (Dirichlet) and x^(p+1) (Neumann) are not reproduced; error > 1000 x round-off."""
    n, halo = 16, p // 2
    g = _uniform((n,), halo)
    x = (np.arange(-halo, n + halo) + 0.5) / n
    deg = p if rule == "dirichlet" else p + 1
    exact = x**deg
    f = _field(jnp.asarray(exact[halo:-halo])[:, None], g)
    side = Dirichlet(value=_zero) if rule == "dirichlet" else Neumann(flux=_zero)
    padded = _bc1(side, side, p).pad(f, 0.0, None)
    err = float(np.max(np.abs(np.asarray(padded[:halo, 0]) - exact[:halo])))
    bound = roundoff_atol(p + 1, float(np.max(np.abs(exact))), "float64")
    assert err > 1000.0 * bound, f"closure degree not tight: err={err:.3e}, bound={bound:.3e}"


# --------------------------------------------------------------------------------------------
# wall flux invariants
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p", ORDERS)
@pytest.mark.parametrize("side", ["low", "high"])
def test_wall_net_normal_flux_zero_noslip(p, side):
    """NoSlip(0) walls: net normal flux sum_f A_f u_n is zero to round-off (face value = closure interpolant)."""
    nx, ny, halo = 12, 10, 3
    g = _uniform((nx, ny), halo, upper=(1.2, 1.0))
    bc = GhostBC(
        rules=((Periodic(), Periodic()), (NoSlip(wall_velocity=(0.0, 0.0)), NoSlip(wall_velocity=(0.0, 0.0)))), order=p
    )
    f = _field(RNG.standard_normal((nx, ny, 2)), g)
    padded = bc.pad(f, 0.0, None)
    area = np.asarray(g.measure("face1"))[:, 0 if side == "low" else -1]
    face = np.asarray(boundary_face_values(bc, padded, g, 1, side))
    assert face.shape == (nx, 2)
    defect = float(np.sum(area * face[:, 1]))
    m = p // 2
    w = np.array([float(x) for x in staggered_weights(p, 0)[1]])
    pp = np.asarray(padded)[halo : halo + nx]
    pts = pp[:, halo - m : halo + m, 1] if side == "low" else pp[:, halo + ny - m : halo + ny + m, 1]
    scale = float(np.sum(area[:, None] * np.abs(w)[None, :] * np.abs(pts)))
    assert_roundoff(defect, scale=scale, n_ops=p + nx, dtype="float64", label=f"noslip_flux_{side}_{p}")


@pytest.mark.parametrize("p", ORDERS)
@pytest.mark.parametrize("side", ["low", "high"])
def test_wall_net_normal_flux_zero_neumann(p, side):
    """Homogeneous Neumann walls: net diffusive flux sum_f A_f du/dn is zero to round-off (scale includes 1/h_n)."""
    nx, ny, halo = 12, 10, 3
    g = _uniform((nx, ny), halo, upper=(1.2, 1.0))
    z2 = _const(0.0)
    bc = GhostBC(rules=((Periodic(), Periodic()), (Neumann(flux=z2), Neumann(flux=z2))), order=p)
    f = _field(RNG.standard_normal((nx, ny, 1)), g)
    padded = bc.pad(f, 0.0, None)
    area = np.asarray(g.measure("face1"))[:, 0 if side == "low" else -1]
    dn = np.asarray(boundary_face_normal_derivative(bc, padded, g, 1, side))
    assert dn.shape == (nx, 1)
    defect = float(np.sum(area * dn[:, 0]))
    m = p // 2
    w = np.array([float(x) for x in staggered_weights(p, 1)[1]])
    pp = np.asarray(padded)[halo : halo + nx]
    pts = pp[:, halo - m : halo + m, 0] if side == "low" else pp[:, halo + ny - m : halo + ny + m, 0]
    scale = float(np.sum(area[:, None] * np.abs(w)[None, :] * np.abs(pts))) / g.spacing[1]
    assert_roundoff(defect, scale=scale, n_ops=p + nx, dtype="float64", label=f"neumann_flux_{side}_{p}")


@pytest.mark.parametrize("p", ORDERS)
def test_boundary_face_values_and_derivative_return_datum(p):
    """Face value returns the Dirichlet datum and the face normal derivative the Neumann flux (p-point stencils)."""
    n, halo = 8, 3
    g = _uniform((n,), halo, upper=(2.0,))
    val = _const(1.25)
    flx = _const(-0.75)
    f = _field(RNG.standard_normal((n, 1)), g)
    bcd = _bc1(Dirichlet(value=val), Dirichlet(value=val), p)
    bcn = _bc1(Neumann(flux=flx), Neumann(flux=flx), p)
    pd, pn = bcd.pad(f, 0.0, None), bcn.pad(f, 0.0, None)
    for side in ("low", "high"):
        scale = float(np.max(np.abs(f.data))) + 1.25
        assert_array_roundoff(
            boundary_face_values(bcd, pd, g, 0, side), [1.25], n_ops=p + 1, dtype="float64", label=f"face_value_{side}"
        )
        assert_array_roundoff(
            boundary_face_normal_derivative(bcn, pn, g, 0, side),
            [-0.75],
            n_ops=p + 1,
            dtype="float64",
            label=f"face_dn_{side}_{scale:.0f}",
        )


# --------------------------------------------------------------------------------------------
# periodic shift invariance
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("axis", [0, 1])
def test_periodic_shift_invariance(order, axis):
    """Periodic pad commutes with cyclic shifts and so does the central stencil (translation invariance)."""
    shape, halo = (10, 8), 3
    g = _uniform(shape, halo)
    bc = GhostBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=order)
    u = RNG.standard_normal((*shape, 1))
    n = shape[axis]
    st_ = CentralDifference(order=order, axis=axis)
    base = st_.apply_padded(bc.pad(_field(u, g), 0.0, None), g)
    for s in (1, 3, n - 1):
        rolled = np.roll(u, s, axis=axis)
        padded = np.asarray(bc.pad(_field(rolled, g), 0.0, None))
        idx = (np.arange(n + 2 * halo) - halo - s) % n
        gather = np.take(np.pad(u, [(halo, halo), (halo, halo), (0, 0)], mode="wrap"), idx + halo, axis=axis)
        # compare the axis-padded slab on the interior of the other axis
        other = 1 - axis
        sl = [slice(None)] * 3
        sl[other] = slice(halo, halo + shape[other])
        assert_array_roundoff(
            padded[tuple(sl)], gather[tuple(sl)], n_ops=1, dtype="float64", label=f"shift_pad_{axis}_{s}"
        )
        out = st_.apply_padded(jnp.asarray(padded), g)
        assert_array_roundoff(
            out, np.roll(base, s, axis=axis), n_ops=order + 1, dtype="float64", label=f"shift_d_{order}_{axis}_{s}"
        )


def test_periodic_on_staggered_grid_wraps_face_counts():
    """On a periodic StaggeredGrid the wrap uses the periodic point counts of the face location (halo <= n_d)."""
    g = StaggeredGrid(shape=(6, 5), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=2)
    data = RNG.standard_normal((6, 5, 1))
    f = Field(jnp.asarray(data), g, "face0", ("u",))
    bc = GhostBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=2)
    p = np.asarray(bc.pad(f, 0.0, None))
    np.testing.assert_array_equal(p, np.pad(data, [(2, 2), (2, 2), (0, 0)], mode="wrap"))


# --------------------------------------------------------------------------------------------
# boundary data: time and parameters
# --------------------------------------------------------------------------------------------


def _inflow_bc(p=4):
    prof = _inflow_profile
    return GhostBC(
        rules=((Inflow(profile=prof), ConvectiveOutflow(speed=1.0)), (Periodic(), Periodic())), order=p
    ), prof


def test_boundary_data_time_and_params():
    """Inflow datum depends on t and params (face value = profile at the wall); d pad / d a passes check_grads."""
    g = _uniform((8, 6), 2)
    bc, prof = _inflow_bc(4)
    f = _field(RNG.standard_normal((8, 6, 1)), g)
    for t, a in ((0.0, 1.0), (0.7, -2.0)):
        padded = bc.pad(f, t, {"a": jnp.asarray(a)})
        wall = jnp.stack(jnp.meshgrid(jnp.zeros(1), (jnp.arange(6) + 0.5) / 6, indexing="ij"), axis=-1)[0]
        expected = prof(wall, t, {"a": jnp.asarray(a)})
        face = boundary_face_values(bc, padded, g, 0, "low")
        assert_array_roundoff(face, expected, n_ops=5, dtype="float64", label=f"inflow_face_t{t}")
    check_grads(
        jax.jit(lambda a, d: bc.pad(Field(d, g, "cell", ("c0",)), 0.4, {"a": a})),
        (jnp.asarray(1.3), jnp.asarray(f.data)),
        order=2,
        modes=("fwd", "rev"),
    )


# --------------------------------------------------------------------------------------------
# convective outflow
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p", ORDERS)
def test_convective_outflow_rate_order(p):
    """Orlanski rate -c du/dn of a translating profile F(x - ct) equals u_t with observed order p (levels 32..256)."""
    c, t, K = 0.8, 0.1, 3.0
    hs, errs = [], []
    for n in (32, 64, 128, 256):
        g = _uniform((n,), p // 2)
        x = np.asarray(g.coordinates("cell")[:, 0])
        u = np.sin(K * (x - c * t))[:, None]
        bc = _bc1(ConvectiveOutflow(speed=c), ConvectiveOutflow(speed=c), p)
        padded = bc.pad(_field(u, g), t, None)
        rate = float(convective_outflow_rate(bc, padded, g, 0, "high")[0])
        exact = -c * K * np.cos(K * (1.0 - c * t))
        hs.append(1.0 / n)
        errs.append(abs(rate - exact))
    # reference_abs per contract section 10: sum|w| max|u| / h_finest with the staggered first-derivative
    # weights of the face derivative (max|u| = 1 for the sine profile).
    _, w = staggered_weights(p, 1)
    sum_w = float(sum(abs(x) for x in w))
    assert_convergence_order(hs, errs, expected=float(p), reference_abs=sum_w / hs[-1], label=f"outflow_rate_{p}")


def test_convective_outflow_rate_requires_outflow_rule():
    """Asking for the outflow rate at a side without ConvectiveOutflow raises ValueError."""
    g = _uniform((8,), 1)
    bc = _bc1(Neumann(flux=_zero), ConvectiveOutflow(speed=1.0), 2)
    padded = bc.pad(_field(jnp.ones((8, 1)), g), 0.0, None)
    with pytest.raises(ValueError, match="ConvectiveOutflow"):
        convective_outflow_rate(bc, padded, g, 0, "low")
    assert convective_outflow_rate(bc, padded, g, 0, "high").shape == (1,)


# --------------------------------------------------------------------------------------------
# corners
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
def test_corner_ghosts_unused_central(order):
    """Perturbing corner ghosts leaves every CentralDifference.apply_padded output unchanged bitwise."""
    halo = order // 2
    g = _uniform((9, 8), halo)
    bc = GhostBC(rules=((Dirichlet(value=_zero), Neumann(flux=_zero)), (Periodic(), Periodic())), order=order)
    padded = bc.pad(_field(RNG.standard_normal((9, 8, 1)), g), 0.0, None)
    bumped = padded
    for sx in (slice(0, halo), slice(-halo, None)):
        for sy in (slice(0, halo), slice(-halo, None)):
            bumped = bumped.at[sx, sy].add(123.456)
    assert not np.array_equal(np.asarray(bumped), np.asarray(padded))
    for axis in (0, 1):
        for der in (1, 2):
            s = CentralDifference(order=order, axis=axis, derivative=der)
            np.testing.assert_array_equal(np.asarray(s.apply_padded(bumped, g)), np.asarray(s.apply_padded(padded, g)))


# --------------------------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------------------------


def test_unsupported_domain_raises():
    """ChebyshevGrid and meshes are outside the allowlist: pad raises ValueError (use the weak family)."""
    bc = _bc1(Dirichlet(value=_zero), Dirichlet(value=_zero), 2)
    cg = ChebyshevGrid(shape=(8,), lower=(0.0,), upper=(1.0,))
    with pytest.raises(ValueError, match="ChebyshevGrid"):
        bc.pad(Field(jnp.zeros((9, 1)), cg, "node", ("u",)), 0.0, None)
    mesh = _ToyMesh(nodes=jnp.zeros((4, 1)), cells=jnp.zeros((2, 2), dtype=jnp.int32), ndim=1)
    with pytest.raises(ValueError, match="_ToyMesh"):
        bc.pad(Field(jnp.zeros((4, 1)), mesh, "node", ("u",)), 0.0, None)


def test_staggered_and_location_rules():
    """StaggeredGrid allows only Periodic; non-cell location on Uniform/Stretched grids raises."""
    sg = StaggeredGrid(shape=(6,), lower=(0.0,), upper=(1.0,), periodic=(True,), halo=1)
    with pytest.raises(ValueError, match="Periodic"):
        _bc1(Neumann(flux=_zero), Neumann(flux=_zero), 2).pad(Field(jnp.zeros((6, 1)), sg, "cell", ("u",)), 0.0, None)
    g = _uniform((6,), 1)
    with pytest.raises(ValueError, match="cell"):
        _bc1(Periodic(), Periodic(), 2).pad(Field(jnp.zeros((7, 1)), g, "node", ("u",)), 0.0, None)


def test_invalid_rules_raise():
    """Invalid static configuration raises ValueError naming the value."""
    with pytest.raises(ValueError, match="order"):
        _bc1(Periodic(), Periodic(), 3)
    with pytest.raises(ValueError, match="Periodic"):
        _bc1(Periodic(), Neumann(flux=_zero), 2)
    with pytest.raises(ValueError, match="speed"):
        _bc1(ConvectiveOutflow(speed=0.0), ConvectiveOutflow(speed=-1.0), 2)
    g1 = _uniform((8,), 1)
    f1 = _field(jnp.ones((8, 1)), g1)
    with pytest.raises(ValueError, match="rules"):
        GhostBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=2).pad(f1, 0.0, None)
    with pytest.raises(ValueError, match="halo"):
        _bc1(Periodic(), Periodic(), 4).pad(f1, 0.0, None)
    with pytest.raises(ValueError, match="wall_velocity"):
        _bc1(NoSlip(wall_velocity=(0.0, 0.0)), NoSlip(wall_velocity=(0.0, 0.0)), 2).pad(f1, 0.0, None)
    with pytest.raises(ValueError, match="halo"):
        _bc1(Periodic(), Periodic(), 2).pad(_field(jnp.ones((2, 1)), _uniform((2,), 3)), 0.0, None)
    with pytest.raises(ValueError, match="cells"):
        _bc1(ConvectiveOutflow(speed=1.0), ConvectiveOutflow(speed=1.0), 6).pad(
            _field(jnp.ones((5, 1)), _uniform((5,), 3)), 0.0, None
        )


def test_residual_raises_for_ghost():
    """The ghost family implements pad; residual raises NotImplementedError by design."""
    g = _uniform((8,), 1)
    bc = _bc1(Periodic(), Periodic(), 2)
    assert bc.kind == "ghost"
    with pytest.raises(NotImplementedError):
        bc.residual(_field(jnp.ones((8, 1)), g), 0.0, None)


def test_boundary_face_helpers_validate_arguments():
    """Face helpers raise ValueError for an invalid axis or a padded array narrower than the stencil."""
    g = _uniform((8,), 1)
    bc = _bc1(Periodic(), Periodic(), 4)
    with pytest.raises(ValueError, match="axis"):
        boundary_face_values(bc, jnp.ones((10, 1)), g, 1, "low")
    with pytest.raises(ValueError, match="halo"):
        boundary_face_values(bc, jnp.ones((10, 1)), g, 0, "low")


# --------------------------------------------------------------------------------------------
# jit, vmap, dtype, AD, retracing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jit_vmap_eager_agree(dtype):
    """jit, vmap and eager agree; dtype of the data is preserved (float32 stays float32)."""
    g = _uniform((8, 6), 2)
    low, high = _all_rules()["inflow"]
    bc = GhostBC(rules=((low, high), (Neumann(flux=_zero), Dirichlet(value=_zero))), order=4)
    batch = jnp.asarray(RNG.standard_normal((3, 8, 6, 1)), dtype=dtype)
    names = ("u",)
    eager = bc.pad(Field(batch[1], g, "cell", names), 0.3, None)
    jitted = jax.jit(lambda a: bc.pad(Field(a, g, "cell", names), 0.3, None))(batch[1])
    vm = jax.vmap(lambda a: bc.pad(Field(a, g, "cell", names), 0.3, None))(batch)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert vm.shape == (3, 12, 10, 1)
    tag = str(np.dtype(dtype))
    assert_array_roundoff(jitted, eager, n_ops=1, dtype=tag, label=f"jit_eager_{tag}")
    assert_array_roundoff(vm[1], eager, n_ops=1, dtype=tag, label=f"vmap_eager_{tag}")


def test_check_grads_pad():
    """The ghost fill is linear in the interior data: forward and reverse derivatives pass check_grads to order 2."""
    g = _uniform((7, 5), 2)
    low, high = _all_rules()["neumann"]
    bc = GhostBC(rules=((low, high), (Dirichlet(value=_zero), ConvectiveOutflow(speed=1.0))), order=4)
    u = jnp.asarray(RNG.standard_normal((7, 5, 1)))
    check_grads(jax.jit(lambda a: bc.pad(Field(a, g, "cell", ("u",)), 0.0, None)), (u,), order=2, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted pad calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _uniform((8,), 2)
    bc = _bc1(Dirichlet(value=_zero), ConvectiveOutflow(speed=1.0), 4)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a):
        return bc.pad(Field(a, g, "cell", ("u",)), 0.0, None)

    jr = jax.jit(run)
    jr(jnp.zeros((8, 1)))
    jr(jnp.ones((8, 1)))


def test_periodic_rule_on_wall_axis_of_staggered_grid_raises():
    """Contract 5.1: a Periodic side on a StaggeredGrid axis with periodic[d] False is rejected, not wrapped."""
    g = StaggeredGrid(shape=(6, 5), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
    f = Field(jnp.zeros((6, 6, 1)), g, "face1", ("v",))
    bc = GhostBC(rules=((Periodic(), Periodic()), (Periodic(), Periodic())), order=2)
    with pytest.raises(ValueError, match="cannot wrap"):
        bc.pad(f, 0.0, None)


@pytest.mark.parametrize("shape", [(6, 5), (4, 3, 5)])
def test_mac_divergence_volume_sum_zero_with_walls(shape):
    """Discrete divergence theorem: sum_c V_c div u telescopes to the zero net wall flux (no-penetration walls)."""
    from cfdlab.fd.mac import mac_divergence

    nd = len(shape)
    g = StaggeredGrid(
        shape=shape, lower=(0.0,) * nd, upper=tuple(1.0 + 0.5 * d for d in range(nd)), periodic=(False,) * nd, halo=1
    )
    comps = []
    for d in range(nd):
        a = RNG.standard_normal((*g.measure(f"face{d}").shape, 1))
        a[(slice(None),) * d + (0,)] = 0.0
        a[(slice(None),) * d + (-1,)] = 0.0
        comps.append(make_field(jnp.asarray(a), g, f"face{d}", ("u",)))
    div = np.asarray(mac_divergence(tuple(comps)).data[..., 0])
    v = np.asarray(g.measure("cell"))
    scale = 0.0
    for d, c in enumerate(comps):
        a = np.abs(np.asarray(c.data[..., 0]))
        hi = np.take(a, np.arange(1, shape[d] + 1), axis=d)
        lo = np.take(a, np.arange(0, shape[d]), axis=d)
        scale += np.sum(v * (hi + lo) / g.spacing[d])
    n_cells = int(np.prod(shape))
    assert_roundoff(
        float(np.sum(v * div)), scale=float(scale), n_ops=n_cells + 2 * nd, dtype="float64", label=f"mac_div_sum_{nd}d"
    )


def test_periodic_halo_exceeding_extent_on_staggered_grid_raises():
    """Periodic wrap needs halo <= n_d (the slab cannot exceed the axis): rejected on a StaggeredGrid too."""
    g = StaggeredGrid(shape=(2,), lower=(0.0,), upper=(1.0,), periodic=(True,), halo=3)
    f = Field(jnp.zeros((2, 1)), g, "face0", ("u",))
    with pytest.raises(ValueError, match=r"halo <= n_d"):
        _bc1(Periodic(), Periodic(), 2).pad(f, 0.0, None)


def test_interior_validates_arguments():
    """interior() rejects a negative halo, ndim above the array rank and a padded array with no interior."""
    padded = jnp.ones((6, 6, 1))
    with pytest.raises(ValueError, match="halo must be >= 0"):
        interior(padded, -1, 2)
    with pytest.raises(ValueError, match="exceeds the array rank"):
        interior(padded, 1, 4)
    with pytest.raises(ValueError, match="no interior"):
        interior(padded, 3, 2)


def test_boundary_face_values_rejects_inconsistent_padded_extent():
    """A padded array whose axis length differs from n + 2 halo is rejected by the face stencil helpers."""
    g = _uniform((8,), 2)
    bc = _bc1(Neumann(flux=_zero), Neumann(flux=_zero), 4)
    with pytest.raises(ValueError, match="expected 12"):
        boundary_face_values(bc, jnp.ones((11, 1)), g, 0, "low")


def test_convective_outflow_rate_rejects_axis_out_of_range():
    """convective_outflow_rate validates the axis against the number of rule pairs before indexing."""
    g = _uniform((8,), 1)
    bc = _bc1(ConvectiveOutflow(speed=1.0), ConvectiveOutflow(speed=1.0), 2)
    with pytest.raises(ValueError, match="axis must satisfy"):
        convective_outflow_rate(bc, jnp.ones((10, 1)), g, 1, "low")
    with pytest.raises(ValueError, match="axis must satisfy"):
        convective_outflow_rate(bc, jnp.ones((10, 1)), g, -1, "high")


# --------------------------------------------------------------------------------------------
# Phase 03 step 3: Extrapolate (transmissive boundary, Toro 2009 chapter 6, doi:10.1007/b79761)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("order", "halo"), [(2, 1), (2, 2), (2, 3), (4, 2), (4, 3), (6, 3)])
def test_extrapolate_ghosts_copy_boundary_cell(order, halo):
    """Transmissive boundary (Toro 2009, ch. 6): every ghost layer equals the adjacent interior cell bitwise."""
    n, ncomp = 7, 3
    data = RNG.standard_normal((n, ncomp))
    g = _uniform((n,), halo)
    out = np.asarray(_bc1(Extrapolate(), Extrapolate(), order).pad(_field(data, g), 0.0, None))
    assert out.shape == (n + 2 * halo, ncomp)
    np.testing.assert_array_equal(out[halo : halo + n], data)
    for j in range(halo):
        np.testing.assert_array_equal(out[j], data[0])
        np.testing.assert_array_equal(out[halo + n + j], data[-1])


@pytest.mark.parametrize("order", ORDERS)
def test_extrapolate_mixed_sides_axes_and_stretched(order):
    """Extrapolate beside other rules: one side copies, the other side keeps its own closure; 2D and stretched grids."""
    halo = order // 2
    data = RNG.standard_normal((6, 1))
    g = _uniform((6,), halo)
    mixed = np.asarray(_bc1(Extrapolate(), Dirichlet(value=_zero), order).pad(_field(data, g), 0.0, None))
    ref = np.asarray(_bc1(Dirichlet(value=_zero), Dirichlet(value=_zero), order).pad(_field(data, g), 0.0, None))
    np.testing.assert_array_equal(mixed[:halo], np.repeat(data[:1], halo, axis=0))
    np.testing.assert_array_equal(mixed[halo + 6 :], ref[halo + 6 :])
    gs = _stretched(6, halo)
    st_out = np.asarray(_bc1(Extrapolate(), Extrapolate(), order).pad(_field(data, gs), 0.0, None))
    np.testing.assert_array_equal(st_out[:halo], np.repeat(data[:1], halo, axis=0))
    data2 = RNG.standard_normal((5, 4, 2))
    g2 = _uniform((5, 4), halo)
    bc2 = GhostBC(rules=((Extrapolate(), Extrapolate()), (Periodic(), Periodic())), order=order)
    out2 = np.asarray(bc2.pad(_field(data2, g2), 0.0, None))
    assert out2.shape == (5 + 2 * halo, 4 + 2 * halo, 2)
    wrapped = np.concatenate([data2[:, -halo:], data2, data2[:, :halo]], axis=1)
    np.testing.assert_array_equal(out2[:halo], np.repeat(wrapped[:1], halo, axis=0))
    np.testing.assert_array_equal(out2[halo + 5 :], np.repeat(wrapped[-1:], halo, axis=0))


def test_extrapolate_single_cell_axis():
    """The closure reads one interior cell only, so an axis with n = 1 is valid (all ghosts copy that cell)."""
    g = _uniform((1,), 2)
    out = np.asarray(_bc1(Extrapolate(), Extrapolate(), 4).pad(_field(np.array([[2.5]]), g), 0.0, None))
    np.testing.assert_array_equal(out, np.full((5, 1), 2.5))


def test_extrapolate_face_helpers_raise():
    """boundary_face_values, boundary_face_normal_derivative and convective_outflow_rate raise naming Extrapolate."""
    g = _uniform((6,), 1)
    bc = _bc1(Extrapolate(), Extrapolate(), 2)
    padded = bc.pad(_field(np.ones((6, 1)), g), 0.0, None)
    for fn in (boundary_face_values, boundary_face_normal_derivative, convective_outflow_rate):
        for side in ("low", "high"):
            with pytest.raises(ValueError, match="Extrapolate"):
                fn(bc, padded, g, 0, side)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_extrapolate_dtype_jit_vmap_grads(dtype):
    """Extrapolate fill: dtype preserved, jit equals eager, vmap equals the loop, check_grads (fill is linear)."""
    g = _uniform((5,), 2)
    bc = _bc1(Extrapolate(), Extrapolate(), 4)
    data = jnp.asarray(RNG.standard_normal((5, 2)), dtype=dtype)

    def fill(u):
        return bc.pad(_field(u, g), 0.0, None)

    eager = fill(data)
    assert eager.dtype == dtype
    np.testing.assert_array_equal(np.asarray(jax.jit(fill)(data)), np.asarray(eager))
    batch = jnp.stack([data, 2.0 * data])
    np.testing.assert_array_equal(np.asarray(jax.vmap(fill)(batch)), np.asarray(jnp.stack([fill(b) for b in batch])))
    if dtype == jnp.float64:
        check_grads(lambda u: fill(jnp.asarray(u)), (data,), order=2, modes=["fwd", "rev"])

    @eqx.debug.assert_max_traces(max_traces=1)
    def traced(u):
        return fill(u)

    tj = jax.jit(traced)
    for k in range(3):
        tj(data + k)

"""Unit tests of cfdlab.fsi.turek_hron (contract docs/design/phase-7F.md revision 2, section 3.13).

Benchmark geometry of Turek and Hron (2006, doi:10.1007/3-540-34596-5_15): channel, cylinder, flag attached on
the cylinder arc, tip point A, all read from a registry ``.params`` row (rule 2). Checked: hand values of the
derived geometry (arc attachment ``c_x + sqrt(r^2 - h_f^2 / 4)``, tip ``c_x + r + l``); the flag mesh tiles the
flag polygon and its left vertices lie on the circle; the wet polyline of the Q2 space runs counterclockwise from
the lower to the upper attachment with the flag perimeter as its length; the marker sets sit on the surfaces
retracted by ``r_d = 0.42 h`` (Breugem 2012, doi:10.1016/j.jcp.2012.02.026) with one common weight summing to
``h`` times the surface length; the flag motion map is a partition of unity (translation and load conservation);
and the D4 checklist of ``drag_lift`` (hand value ``-rho_f sum_k F_k dV_k``, shape and dtype incl. vmap, jit equals
eager, check_grads, no retracing) and the ValueError rules of every constructor.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.ibm_fluid import RETRACTION_OVER_H
from cfdlab.fsi.turek_hron import (
    TurekHronGeometry,
    body_markers,
    drag_lift,
    flag_boundary,
    flag_kinematics,
    flag_mesh,
)
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

F64 = np.float64
H_GRID = 0.005  # marker spacing of the D / h = 20 level
RHO_F = 1000.0
# Integer geometry of the int-config case: L, H, cx, cy, r, l, h_f, Ax, Ay.
INT_ROW = (40, 8, 4, 4, 2, 6, 2, 12, 4)


def _geom():
    row = np.asarray(reference("turek_hron2006_cfd.params").value)[0]
    return TurekHronGeometry.from_params(row)


def _space(nx=8, ny=2):
    return FunctionSpace(flag_mesh(_geom(), nx, ny), 2, components=2)


def _shoelace(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _flag_slots(geom, body):
    """Active flag slots: right of both the retracted circle ``c_x + r - r_d`` and the attachment ``attach_x``."""
    pos = np.asarray(body.markers.positions)
    act = np.asarray(body.markers.active)
    cut = (geom.center_x + geom.radius - RETRACTION_OVER_H * H_GRID + geom.attach_x) / 2
    return act & (pos[:, 0] > cut)


def test_geometry_hand_values():
    """Turek-Hron definitions: attachment on the arc, tip x = c_x + r + l, D = 2 r, A from the params row."""
    g = _geom()
    attach = 0.2 + math.sqrt(0.05**2 - 0.01**2)
    assert_roundoff(g.attach_x - attach, scale=1.0, n_ops=8, dtype=F64, label="attach_x")
    assert_roundoff(g.tip_x - 0.6, scale=1.0, n_ops=4, dtype=F64, label="tip_x")
    assert_roundoff(g.diameter - 0.1, scale=0.1, n_ops=2, dtype=F64, label="diameter")
    assert (g.point_a_x, g.point_a_y, g.length, g.height) == (0.6, 0.2, 2.5, 0.41)


def test_geometry_same_for_every_params_table():
    """The trailing nine columns of every turek_hron2006_* params table give one and the same geometry."""
    keys = ("csm", "cfd", "fsi1", "fsi2", "fsi3")
    rows = [np.atleast_2d(np.asarray(reference(f"turek_hron2006_{k}.params").value))[0] for k in keys]
    geoms = [TurekHronGeometry.from_params(r) for r in rows]
    assert all(gm == geoms[0] for gm in geoms[1:])


def test_int_config_accepted():
    """Static float configuration accepts ints (section 2.1) and stores floats."""
    g = TurekHronGeometry.from_params(np.asarray(INT_ROW))
    assert isinstance(g.radius, float)
    assert g.tip_x == 12.0
    assert_roundoff(g.attach_x - (4.0 + math.sqrt(3.0)), scale=4.0, n_ops=8, dtype=F64, label="int_attach")


_BAD = {
    "radius": {"radius": 0.0},
    "thickness_vs_radius": {"flag_thickness": 0.1},
    "length": {"flag_length": -0.1},
    "tip_outside_channel": {"flag_length": 2.4},
    "cylinder_outside_channel": {"center_y": 0.03},
    "point_a_outside_flag": {"point_a_y": 0.3},
}


@pytest.mark.parametrize("rule", sorted(_BAD))
def test_invalid_config_raises(rule):
    """ValueError rules: positive sizes, flag thinner than the cylinder, body inside the channel, A on the flag."""
    g = _geom()
    kw = {f: getattr(g, f) for f in g.__dataclass_fields__} | _BAD[rule]
    with pytest.raises(ValueError, match="TurekHronGeometry"):
        TurekHronGeometry(**kw)


@pytest.mark.parametrize("rule", ["short_row", "mesh_nx", "mesh_ny", "marker_h", "deformed_shape"])
def test_invalid_arguments_raise(rule):
    """ValueError rules of from_params (nine geometry columns), flag_mesh (nx, ny >= 1) and body_markers (h > 0)."""
    g = _geom()
    calls = {
        "short_row": lambda: TurekHronGeometry.from_params(np.ones(5)),
        "mesh_nx": lambda: flag_mesh(g, 0, 2),
        "mesh_ny": lambda: flag_mesh(g, 4, 0),
        "marker_h": lambda: body_markers(g, 0.0, None),
        "deformed_shape": lambda: body_markers(g, H_GRID, jnp.ones((1, 2))),
    }
    with pytest.raises(ValueError, match=r"from_params|flag_mesh|body_markers"):
        calls[rule]()


@pytest.mark.parametrize(("nx", "ny"), [(4, 1), (20, 2)])
def test_flag_mesh_tiles_flag(nx, ny):
    """Flag mesh: (nx+1)(ny+1) vertices, left vertices on the circle, right ones at the tip, areas tile the polygon."""
    g = _geom()
    mesh = flag_mesh(g, nx, ny)
    p = np.asarray(mesh.nodes).reshape(ny + 1, nx + 1, 2)
    assert np.asarray(mesh.cells).shape == (nx * ny, 4)
    left, right = p[:, 0], p[:, -1]
    circle = np.max(np.abs(np.hypot(left[:, 0] - g.center_x, left[:, 1] - g.center_y) - g.radius))
    assert_roundoff(circle, scale=g.radius, n_ops=16, dtype=F64, label="left_on_circle")
    assert_roundoff(np.max(np.abs(right[:, 0] - g.tip_x)), scale=g.tip_x, n_ops=8, dtype=F64, label="right_at_tip")
    boundary = np.concatenate([p[0, :], p[1:, -1], p[-1, -2::-1], p[-2:0:-1, 0]])
    area = float(jnp.sum(mesh.measure("cell")))
    assert_roundoff(area - _shoelace(boundary), scale=_shoelace(boundary), n_ops=4 * nx * ny, dtype=F64, label="area")


def test_flag_boundary_polyline():
    """Wet polyline: 4 nx + 2 ny + 1 Q2 nodes, counterclockwise from the lower to the upper attachment, A on it."""
    g, nx, ny = _geom(), 8, 2
    space = _space(nx, ny)
    clamped, wet = flag_boundary(space, g)
    nodes = np.asarray(space.nodes)
    assert wet.shape == (4 * nx + 2 * ny + 1,)
    assert clamped.shape == (2 * (2 * ny + 1),)
    p = nodes[np.asarray(wet)]
    yb, yt = g.center_y - g.flag_thickness / 2, g.center_y + g.flag_thickness / 2
    ends = np.abs(p[[0, -1]] - [[g.attach_x, yb], [g.attach_x, yt]]).max()
    assert_roundoff(ends, scale=g.tip_x, n_ops=8, dtype=F64, label="polyline_ends")
    length = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
    perimeter = 2 * (g.tip_x - g.attach_x) + g.flag_thickness
    assert_roundoff(length - perimeter, scale=perimeter, n_ops=len(p), dtype=F64, label="polyline_length")
    assert _shoelace(p) > 0.0  # counterclockwise (closed by the straight attachment chord)
    tip = np.min(np.hypot(p[:, 0] - g.point_a_x, p[:, 1] - g.point_a_y))
    assert_roundoff(tip, scale=g.tip_x, n_ops=8, dtype=F64, label="A_is_wet")
    left = nodes[np.asarray(clamped)[::2] // 2]
    assert np.all(left[:, 0] <= g.center_x + g.radius)  # clamped nodes are on the attachment edge


@pytest.mark.slow  # 10.5 s measured on the loaded laptop (16.8 s with a concurrent spike run)
def test_body_markers_reference_surfaces():
    """Reference markers: cylinder on radius r - r_d without the flag arc, flag on the retracted rectangle."""
    g = _geom()
    body = body_markers(g, H_GRID, None)
    rd = RETRACTION_OVER_H * H_GRID
    pos, w = np.asarray(body.markers.positions), np.asarray(body.weights)
    flag = _flag_slots(g, body)
    cyl = np.asarray(body.markers.active) & ~flag
    rad = np.hypot(pos[cyl, 0] - g.center_x, pos[cyl, 1] - g.center_y)
    assert_roundoff(np.max(np.abs(rad - (g.radius - rd))), scale=g.radius, n_ops=16, dtype=F64, label="cyl_radius")
    theta = np.arctan2(pos[cyl, 1] - g.center_y, pos[cyl, 0] - g.center_x)
    assert not np.any((np.abs(g.radius * np.sin(theta)) < g.flag_thickness / 2) & (np.cos(theta) > 0))
    yb, yt = g.center_y - g.flag_thickness / 2 + rd, g.center_y + g.flag_thickness / 2 - rd
    q = pos[flag]
    off = np.min(np.abs(np.stack([q[:, 1] - yb, q[:, 1] - yt, q[:, 0] - (g.tip_x - rd)])), axis=0)
    assert_roundoff(np.max(off), scale=g.tip_x, n_ops=8, dtype=F64, label="flag_on_retracted_rectangle")
    perimeter = 2 * (g.tip_x - g.attach_x) + g.flag_thickness
    n_c = math.ceil(2 * math.pi * (g.radius - rd) / H_GRID)
    total = (perimeter + 2 * math.pi * (g.radius - rd) * cyl.sum() / n_c) * H_GRID
    assert_roundoff(w.sum() - total, scale=total, n_ops=w.size, dtype=F64, label="weights_total")
    assert np.all(w == w[0])  # one common weight: J P S symmetric (Phase 05 option b CG)
    assert np.all(np.diff(np.flatnonzero(flag)) == 1)
    assert np.all(np.asarray(body.velocity) == 0.0)


def test_body_markers_deformed_translation():
    """A uniform translation c of the wet nodes moves every flag marker by c and leaves the cylinder in place."""
    g = _geom()
    space = _space()
    _, wet = flag_boundary(space, g)
    p = jnp.asarray(np.asarray(space.nodes)[np.asarray(wet)])
    c = jnp.asarray([1.0e-3, -2.0e-3])
    b0, b1 = body_markers(g, H_GRID, p), body_markers(g, H_GRID, p + c)
    flag = _flag_slots(g, b0)
    d = np.asarray(b1.markers.positions) - np.asarray(b0.markers.positions)
    shift = np.abs(d[flag] - np.asarray(c)).max()  # positions of size tip_x cancel in d: that is the operand scale
    assert_roundoff(shift, scale=g.tip_x, n_ops=16, dtype=F64, label="shift")
    assert_roundoff(np.abs(d[~flag]).max(), scale=g.radius, n_ops=1, dtype=F64, label="cylinder_fixed")


def test_flag_kinematics_partition_of_unity():
    """Flag motion map W: partition of unity, so translations and the total flag marker load are kept.

    Rows sum to 1 on the flag and 0 on the cylinder: markers(c, c) shifts the flag by c, markers(0, 0) is the
    reference set, and the nodal load W^T ell keeps the total flag marker load.
    """
    g = _geom()
    space = _space()
    _, wet = flag_boundary(space, g)
    p = jnp.asarray(np.asarray(space.nodes)[np.asarray(wet)])
    kin = flag_kinematics(g, H_GRID, p)
    ref = body_markers(g, H_GRID, p)
    flag = _flag_slots(g, ref)
    rows = np.asarray(kin.interp).sum(axis=1)
    assert_array_roundoff(rows, flag.astype(float), n_ops=4, dtype=F64, label="partition_of_unity")
    zero = jnp.zeros(2 * p.shape[0])
    b0 = kin.markers(zero, zero, 0.01)
    assert_array_roundoff(b0.markers.positions, ref.markers.positions, n_ops=4, dtype=F64, label="reference")
    c = jnp.tile(jnp.asarray([1.0e-3, -2.0e-3]), p.shape[0])
    d = np.asarray(kin.markers(c, c, 0.01).markers.positions - ref.markers.positions)
    target = np.where(flag[:, None], [1.0e-3, -2.0e-3], 0.0)
    assert_roundoff(np.abs(d - target).max(), scale=g.tip_x, n_ops=16, dtype=F64, label="translation")
    ell = jnp.ones_like(ref.markers.positions)
    total = np.asarray(kin.interface_load(ell)).reshape(-1, 2).sum(axis=0)
    assert_array_roundoff(total, [flag.sum()] * 2, n_ops=len(flag), dtype=F64, label="load_conservation")
    vol = np.asarray(kin.inner_volume)
    area = (g.tip_x - g.attach_x) * g.flag_thickness
    assert_roundoff(vol.sum() - area, scale=area, n_ops=len(vol), dtype=F64, label="inner_volume")
    assert np.all(vol[~flag] == 0.0)


def _record(dtype: Any = F64):
    body = body_markers(_geom(), H_GRID, None)
    body = jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, body)
    cap = body.weights.shape[0]
    k = jnp.arange(cap, dtype=dtype)
    force = jnp.stack([jnp.ones((cap,), dtype), k / cap], axis=-1)
    return force, body


def test_drag_lift_hand_value():
    """Immersed-boundary body force: (drag, lift) = -rho_f sum_k F_k dV_k (Uhlmann 2005, steady: no inner term)."""
    force, body = _record()
    w = np.asarray(body.weights)
    expect = -RHO_F * np.array([w.sum(), (w * np.asarray(force[:, 1])).sum()])
    got = drag_lift((force, body), _geom(), {"rho_f": RHO_F})
    assert got.shape == (2,)
    assert_array_roundoff(got, expect, n_ops=w.size, dtype=F64, label="drag_lift")


def test_drag_lift_dtype_vmap_jit():
    """D4: float32 stays float32; vmap over a batch of forces; jit equals eager; check_grads; no retracing."""
    force32, body32 = _record(jnp.float32)
    geom, params = _geom(), {"rho_f": RHO_F}
    assert drag_lift((force32, body32), geom, params).dtype == jnp.float32
    force, body = _record()
    batch = jnp.stack([force, 2.0 * force])
    out = jax.vmap(lambda f: drag_lift((f, body), geom, params))(batch)
    assert out.shape == (2, 2)
    assert_array_roundoff(out[1], 2.0 * out[0], n_ops=2, dtype=F64, label="vmap_linear")
    jitted = eqx.filter_jit(eqx.debug.assert_max_traces(lambda f: drag_lift((f, body), geom, params), max_traces=1))
    assert_array_roundoff(jitted(force), drag_lift((force, body), geom, params), n_ops=4, dtype=F64, label="jit")
    jitted(2.0 * force)
    check_grads(lambda f: drag_lift((jnp.asarray(f), body), geom, params), (force,), order=1, modes=("fwd", "rev"))


def test_drag_lift_requires_density():
    """ValueError rule: params must carry a positive rho_f."""
    with pytest.raises(ValueError, match="rho_f"):
        drag_lift(_record(), _geom(), {"rho_f": 0.0})

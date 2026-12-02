"""Turek-Hron benchmark geometry, flag mesh, immersed-boundary marker sets and body forces (Phase 7F, section 3.13).

Discretization: the benchmark of Turek and Hron (2006): a channel ``[0, L] x [0, H]`` with a fixed cylinder of
radius ``r`` centred at ``(c_x, c_y)`` and an elastic flag of length ``l`` and thickness ``h_f`` attached to its
downstream side; the flag occupies ``x_a(y) <= x <= c_x + r + l``, ``|y - c_y| <= h_f / 2`` with the arc
``x_a(y) = c_x + sqrt(r^2 - (y - c_y)^2)``, and the tip point is ``A``. Every number comes from a registry
``.params`` row (``TurekHronGeometry.from_params``, the trailing nine columns ``L, H, cx, cy, r, l, h, Ax, Ay`` of
every ``turek_hron2006_*`` params table). ``flag_mesh`` is a structured quadrilateral mesh of the flag whose left
vertices lie on the arc (straight-sided cells, so Q2 midside nodes on the left edge sit on the chords).
``body_markers`` places immersed-boundary markers on the cylinder (Phase 05 ``circle_body`` spacing, without the
arc covered by the flag) and on the flag surface polyline, each retracted inward by ``r_d = RETRACTION_OVER_H h``
(Breugem 2012, the Phase 05 option b calibration). ``flag_kinematics`` is the marker motion map of the flag
surface for ``SurfaceKinematics``; ``drag_lift`` sums the immersed-boundary force of the whole body.

Design order: geometry only (exact up to round-off); the marker sets carry the first-order diffuse-interface error
of the Phase 05 option b method.

AD modes: ``drag_lift`` is linear in the marker force (all modes). ``flag_mesh``, ``flag_boundary``,
``body_markers`` and ``flag_kinematics`` are setup-time constructions from concrete arrays (outside ``jit``).

Invariants: the flag-mesh cell areas tile the flag polygon; the left flag vertices lie on the cylinder circle; the
flag interpolation rows sum to one, so a uniform translation of the wet nodes translates the flag markers and the
nodal load conserves the total marker load; ``drag_lift`` is ``-rho_f sum_k F_k dV_k``.

Limitations: the retraction offsets of ``flag_kinematics`` use the reference normals (exact for translations, an
``O(theta r_d)`` error for a rotation ``theta`` of a surface segment; the steady FSI1 tip rotation is about
``2e-3``); ``body_markers`` with ``deformed`` sets the marker count per segment from the deformed lengths, so it is a
setup-time function; markers on the cylinder arc covered by the flag are dropped (the union body has no surface
there).

References
----------
- Turek, S. and Hron, J. (2006). Proposal for numerical benchmarking of fluid-structure interaction between an
  elastic object and laminar incompressible flow. In Fluid-Structure Interaction, Lect. Notes Comput. Sci. Eng.
  53, 371-385. doi:10.1007/3-540-34596-5_15
- Breugem, W.-P. (2012). A second-order accurate immersed boundary method for fully resolved simulations of
  particle-laden flows. J. Comput. Phys. 231, 4469-4498. doi:10.1016/j.jcp.2012.02.026
- Uhlmann, M. (2005). An immersed boundary method with direct forcing for the simulation of particulate flows.
  J. Comput. Phys. 209, 448-476. doi:10.1016/j.jcp.2005.03.017
"""

import math
from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.ibm_fluid import RETRACTION_OVER_H, SurfaceKinematics, join_bodies
from cfdlab.ibm.transfer import LagrangianBody
from cfdlab.meshes.quad import QuadMesh
from cfdlab.particles.container import add_particles, empty_container

__all__ = [
    "FLAG_SPACING_OVER_H",
    "TurekHronGeometry",
    "body_markers",
    "drag_lift",
    "flag_boundary",
    "flag_kinematics",
    "flag_mesh",
]

_N_GEOMETRY = 9  # trailing params columns L, H, cx, cy, r, l, h, Ax, Ay of every turek_hron2006_* table
FLAG_SPACING_OVER_H = 1.25  # flag marker spacing / h: at <= h the straight flag rows make J P S singular (S-TH)
_EDGE_ULPS = 64.0  # classification slack, in units of eps times the channel length (exact-by-construction nodes)


def _concrete(name: str, a: Any) -> np.ndarray:
    try:
        return np.asarray(a, dtype=np.float64)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError(f"turek_hron needs a concrete {name} (build it outside jit)") from err


class TurekHronGeometry(eqx.Module):
    """Final. Channel, cylinder, flag and tip point of the Turek-Hron benchmark (static floats, metres).

    Parameters
    ----------
    length, height : float
        Channel ``[0, L] x [0, H]``.
    center_x, center_y : float
        Cylinder centre ``C``.
    radius : float
        Cylinder radius ``r``.
    flag_length : float
        Flag length ``l`` from the cylinder surface (``tip_x = c_x + r + l``).
    flag_thickness : float
        Flag thickness ``h_f`` (``0 < h_f < 2 r``), centred on ``y = c_y``.
    point_a_x, point_a_y : float
        Reference point ``A`` (on the flag).

    Raises
    ------
    ValueError
        If a size is not positive, ``h_f >= 2 r``, the cylinder or the flag leaves the channel, or ``A`` is not on
        the flag.

    Notes
    -----
    The flag attaches to the arc at ``x_a(y) = c_x + sqrt(r^2 - (y - c_y)^2)``, ``|y - c_y| <= h_f / 2``; its
    corners are ``(x_a(c_y -+ h_f / 2), c_y -+ h_f / 2)`` with ``attach_x = c_x + sqrt(r^2 - h_f^2 / 4)``.

    References
    ----------
    - Turek, S. and Hron, J. (2006). doi:10.1007/3-540-34596-5_15
    """

    length: float = eqx.field(static=True, converter=float)
    height: float = eqx.field(static=True, converter=float)
    center_x: float = eqx.field(static=True, converter=float)
    center_y: float = eqx.field(static=True, converter=float)
    radius: float = eqx.field(static=True, converter=float)
    flag_length: float = eqx.field(static=True, converter=float)
    flag_thickness: float = eqx.field(static=True, converter=float)
    point_a_x: float = eqx.field(static=True, converter=float)
    point_a_y: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Raise ValueError on a geometry that is not a flag attached to a cylinder inside the channel."""
        sizes = ("length", "height", "radius", "flag_length", "flag_thickness")
        for name in sizes:
            if not getattr(self, name) > 0.0:
                raise ValueError(f"TurekHronGeometry.{name} must be > 0, got {getattr(self, name)}")
        if not self.flag_thickness < 2.0 * self.radius:
            raise ValueError(f"TurekHronGeometry.flag_thickness must be < 2 radius, got {self.flag_thickness}")
        cx, cy, r = self.center_x, self.center_y, self.radius
        if not (cx - r > 0.0 and cy - r > 0.0 and cy + r < self.height and self.tip_x < self.length):
            raise ValueError("TurekHronGeometry: the cylinder and the flag must lie inside the channel")
        on_flag = self.attach_x <= self.point_a_x <= self.tip_x and abs(self.point_a_y - cy) <= self.flag_thickness / 2
        if not on_flag:
            raise ValueError(f"TurekHronGeometry: point A ({self.point_a_x}, {self.point_a_y}) is not on the flag")

    @classmethod
    def from_params(cls, row: Float[Array, " n"] | np.ndarray) -> "TurekHronGeometry":
        """Return the geometry of a ``turek_hron2006_*.params`` row (its trailing nine columns).

        Parameters
        ----------
        row : Array of shape (n,), n >= 9
            One params row; the last nine entries are ``L, H, cx, cy, r, l, h, Ax, Ay`` in every table.

        Returns
        -------
        TurekHronGeometry
            The benchmark geometry.

        Raises
        ------
        ValueError
            If ``row`` is not one-dimensional with at least nine entries, or from the geometry checks.
        """
        a = _concrete("params row", row)
        if a.ndim != 1 or a.size < _N_GEOMETRY:
            raise ValueError(f"TurekHronGeometry.from_params needs a 1D row of >= {_N_GEOMETRY} entries, got {a.shape}")
        g = [float(v) for v in a[-_N_GEOMETRY:]]
        return cls(
            length=g[0],
            height=g[1],
            center_x=g[2],
            center_y=g[3],
            radius=g[4],
            flag_length=g[5],
            flag_thickness=g[6],
            point_a_x=g[7],
            point_a_y=g[8],
        )

    @property
    def diameter(self) -> float:
        """Cylinder diameter ``D = 2 r``."""
        return 2.0 * self.radius

    @property
    def tip_x(self) -> float:
        """Flag tip abscissa ``c_x + r + l``."""
        return self.center_x + self.radius + self.flag_length

    @property
    def attach_x(self) -> float:
        """Abscissa of the flag corners on the arc, ``c_x + sqrt(r^2 - h_f^2 / 4)``."""
        return self.center_x + math.sqrt(self.radius**2 - (self.flag_thickness / 2) ** 2)

    def arc_x(self, y: np.ndarray) -> np.ndarray:
        """Return ``x_a(y) = c_x + sqrt(r^2 - (y - c_y)^2)`` (NumPy, setup time).

        Parameters
        ----------
        y : ndarray
            Ordinates with ``|y - c_y| <= r``.

        Returns
        -------
        ndarray
            Abscissae on the downstream half of the circle.
        """
        return self.center_x + np.sqrt(self.radius**2 - (np.asarray(y) - self.center_y) ** 2)


def flag_mesh(geom: TurekHronGeometry, nx: int, ny: int) -> QuadMesh:
    """Return the structured ``nx x ny`` quadrilateral mesh of the flag, left vertices on the cylinder arc.

    Parameters
    ----------
    geom : TurekHronGeometry
        Benchmark geometry.
    nx, ny : int
        Cells along and across the flag, ``>= 1``.

    Returns
    -------
    QuadMesh
        Vertex ``(i, j)`` (index ``j (nx + 1) + i``) at ``y_j = c_y - h_f / 2 + h_f j / ny``,
        ``x_ij = x_a(y_j) + (tip_x - x_a(y_j)) i / nx``; cells counterclockwise. Q2-ready: a degree-2
        ``FunctionSpace`` on it is subparametric (straight cell edges, so left midside nodes lie on the chords).

    Raises
    ------
    ValueError
        If ``nx < 1`` or ``ny < 1``.
    """
    if nx < 1 or ny < 1:
        raise ValueError(f"flag_mesh needs nx, ny >= 1, got ({nx}, {ny})")
    y = geom.center_y - geom.flag_thickness / 2 + geom.flag_thickness * np.arange(ny + 1) / ny
    xl = geom.arc_x(y)
    s = np.arange(nx + 1) / nx
    x = xl[:, None] + (geom.tip_x - xl)[:, None] * s[None, :]
    nodes = np.stack([x, np.broadcast_to(y[:, None], x.shape)], axis=-1).reshape(-1, 2)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    a = (j * (nx + 1) + i).reshape(-1)
    cells = np.stack([a, a + 1, a + nx + 2, a + nx + 1], axis=-1).astype(np.int32)
    return QuadMesh(jnp.asarray(nodes), jnp.asarray(cells))


def flag_boundary(space: FunctionSpace, geom: TurekHronGeometry) -> tuple[Int[Array, " nc"], Int[Array, " n_wet"]]:
    """Return the clamped dofs (attachment edge) and the wet nodes (polyline order) of a space on ``flag_mesh``.

    Parameters
    ----------
    space : FunctionSpace
        Two-component space on ``flag_mesh(geom, nx, ny)`` (any degree).
    geom : TurekHronGeometry
        The geometry of the mesh.

    Returns
    -------
    tuple of (Array of shape (nc,), Array of shape (n_wet,)), int
        Interleaved dofs ``2 a, 2 a + 1`` of every node ``a`` on the attachment edge (sorted), and the wet nodes
        counterclockwise from the lower attachment corner: the lower edge by increasing ``x``, the tip edge by
        increasing ``y``, the upper edge by decreasing ``x`` (``4 nx + 2 ny + 1`` nodes for Q2). The attachment
        corners are both clamped and wet (their load goes to the support).

    Raises
    ------
    ValueError
        If the space nodes are not concrete.
    """
    p = _concrete("space nodes", space.nodes)
    x, y = p[:, 0], p[:, 1]
    slack = _EDGE_ULPS * float(np.finfo(np.float64).eps) * geom.length
    yb, yt = geom.center_y - geom.flag_thickness / 2, geom.center_y + geom.flag_thickness / 2
    left = x - geom.arc_x(np.clip(y, yb, yt)) <= slack
    bottom, top = np.abs(y - yb) <= slack, np.abs(y - yt) <= slack
    right = (np.abs(x - geom.tip_x) <= slack) & ~bottom & ~top
    lo, hi, mid = np.flatnonzero(bottom), np.flatnonzero(top), np.flatnonzero(right)
    wet = np.concatenate([lo[np.argsort(x[lo])], mid[np.argsort(y[mid])], hi[np.argsort(-x[hi])]])
    a = np.flatnonzero(left)
    clamped = np.sort(np.concatenate([2 * a, 2 * a + 1]))
    return jnp.asarray(clamped.astype(np.int32)), jnp.asarray(wet.astype(np.int32))


def _polyline_markers(
    p: np.ndarray, ds: float, h: float, rd: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Markers at uniform arclength on the polyline ``p``, retracted to the left by ``rd``.

    ``n = ceil(S / ds)`` markers at arclength ``(k + 1/2) S / n`` of the total length ``S`` (independent of how many
    nodes subdivide the polyline), each shifted along the inward normal of its segment. Returns positions, weights
    ``S h / n``, segment index ``j`` and fraction ``s`` along that segment.
    """
    e = np.diff(p, axis=0)
    lengths = np.hypot(e[:, 0], e[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(cum[-1])
    n = max(1, math.ceil(total / ds))
    arc = (np.arange(n) + 0.5) * total / n
    seg = np.clip(np.searchsorted(cum, arc, side="right") - 1, 0, len(lengths) - 1)
    frac = (arc - cum[seg]) / lengths[seg]
    inward = np.stack([-e[seg, 1], e[seg, 0]], axis=-1) / lengths[seg, None]  # counterclockwise: interior on the left
    pos = p[seg] + frac[:, None] * e[seg] + rd * inward
    return pos, np.full(n, total / n * h), seg, frac


def _cylinder_markers(geom: TurekHronGeometry, h: float, rd: float) -> tuple[np.ndarray, np.ndarray]:
    """Phase 05 ``circle_body`` markers on radius ``r - r_d`` without the arc covered by the flag."""
    rr = geom.radius - rd
    n = math.ceil(2.0 * math.pi * rr / h)
    theta = 2.0 * math.pi * np.arange(n) / n
    keep = ~((np.abs(geom.radius * np.sin(theta)) < geom.flag_thickness / 2) & (np.cos(theta) > 0.0))
    pos = np.stack([geom.center_x + rr * np.cos(theta), geom.center_y + rr * np.sin(theta)], axis=-1)[keep]
    return pos, np.full(pos.shape[0], 2.0 * math.pi * rr / n * h)


def _reference_polyline(geom: TurekHronGeometry) -> np.ndarray:
    yb, yt = geom.center_y - geom.flag_thickness / 2, geom.center_y + geom.flag_thickness / 2
    return np.array([[geom.attach_x, yb], [geom.tip_x, yb], [geom.tip_x, yt], [geom.attach_x, yt]])


def _body(pos: np.ndarray, weights: np.ndarray, dtype: Any) -> LagrangianBody:
    p = jnp.asarray(pos, dtype)
    dv = jnp.asarray(weights, dtype)
    cap = p.shape[0]
    markers = add_particles(empty_container(cap, 2, dtype), p, jnp.zeros_like(p), dv, jnp.ones((cap,), bool))
    return LagrangianBody(markers=markers, weights=dv, velocity=jnp.zeros_like(p))


def _flag_parts(
    geom: TurekHronGeometry, h: float, deformed: Float[Array, "n_wet 2"] | None
) -> tuple[LagrangianBody, int, np.ndarray, np.ndarray, int]:
    """Return the joined body, the cylinder slot count, flag segment indices and fractions, the node count."""
    if not h > 0.0:
        raise ValueError(f"body_markers needs h > 0, got {h}")
    rd = RETRACTION_OVER_H * h
    if not rd < geom.flag_thickness / 2:
        raise ValueError(f"body_markers: retraction {rd} must be < half the flag thickness {geom.flag_thickness / 2}")
    if deformed is None:
        poly, dtype = _reference_polyline(geom), jnp.result_type(float)
    else:
        poly, dtype = _concrete("deformed", deformed), deformed.dtype
        if poly.ndim != 2 or poly.shape[0] < 2 or poly.shape[1] != 2:
            raise ValueError(f"body_markers: deformed must have shape (n_wet >= 2, 2), got {poly.shape}")
    cpos, cw = _cylinder_markers(geom, h, rd)
    fpos, fw, seg, frac = _polyline_markers(poly, FLAG_SPACING_OVER_H * h, h, rd)
    # One common weight (surface length times h over the marker count): J P S is then symmetric positive
    # semi-definite (Phase 05 assemble_forcing_matrix), which the option b CG solve needs; unequal per-segment
    # weights made it non-symmetric and indefinite (spike S-TH, debug cycle 1).
    common = (cw.sum() + fw.sum()) / (cw.size + fw.size)
    body = join_bodies(_body(cpos, np.full(cw.size, common), dtype), _body(fpos, np.full(fw.size, common), dtype))
    return body, cpos.shape[0], seg, frac, poly.shape[0]


def body_markers(geom: TurekHronGeometry, h: float, deformed: Float[Array, "n_wet 2"] | None) -> LagrangianBody:
    """Return the immersed-boundary markers of the cylinder plus flag at marker spacing ``h``.

    Parameters
    ----------
    geom : TurekHronGeometry
        Benchmark geometry.
    h : float
        Grid spacing ``> 0`` (marker spacing at most ``h``; retraction ``r_d = RETRACTION_OVER_H h < h_f / 2``).
    deformed : Array of shape (n_wet, 2) or None
        Wet-node positions of the flag surface in the polyline order of ``flag_boundary`` (concrete); None for the
        reference flag rectangle (corners ``(attach_x, c_y -+ h_f / 2)``, ``(tip_x, c_y -+ h_f / 2)``).

    Returns
    -------
    LagrangianBody
        Cylinder slots first (``n_c = ceil(2 pi (r - r_d) / h)`` angles ``2 pi k / n_c`` on radius ``r - r_d``, without
        those with ``|r sin theta| < h_f / 2`` and ``cos theta > 0``), then the flag slots: ``ceil(S_f /
        (FLAG_SPACING_OVER_H h))`` markers at uniform arclength along the polyline of length ``S_f`` (independent of the
        node subdivision; marker rows at spacing ``<= h`` along the straight, grid-aligned flag make ``J P S`` singular:
        alternating forces of the two rows spread to a gradient, S-TH diagnostic), shifted by ``r_d`` along the inward
        normal of their segment. Every slot carries the same weight ``S h / n`` (``S`` the kept cylinder arc plus the
        polyline length, ``n`` the marker count), so the option b forcing matrix ``J P S`` is symmetric positive
        semi-definite. The weights only rescale the unknown forces: the option b solve fixes the spread products ``F_k
        Delta V_k``, so the body force ``-sum_k F_k Delta V_k`` does not depend on them. Every slot is active;
        velocities are zero; dtype of ``deformed`` (default float otherwise).

    Raises
    ------
    ValueError
        If ``h <= 0``, the retraction is not below ``h_f / 2``, or ``deformed`` is not an ``(n >= 2, 2)`` array.

    References
    ----------
    - Breugem, W.-P. (2012). doi:10.1016/j.jcp.2012.02.026
    """
    return _flag_parts(geom, h, deformed)[0]


def flag_kinematics(geom: TurekHronGeometry, h: float, wet_positions: Float[Array, "n_wet 2"]) -> SurfaceKinematics:
    """Return the ``SurfaceKinematics`` of the flag surface for the reference wet nodes ``wet_positions``.

    Parameters
    ----------
    geom : TurekHronGeometry
        Benchmark geometry.
    h : float
        Grid spacing ``> 0``.
    wet_positions : Array of shape (n_wet, 2)
        Reference wet-node positions in ``flag_boundary`` order (concrete).

    Returns
    -------
    SurfaceKinematics
        ``body = body_markers(geom, h, wet_positions)``; ``interp`` with rows ``(1 - s, s)`` on the two nodes of the
        segment of each flag marker (zero rows on the cylinder), so ``X = X^ref + W x`` keeps the reference
        retraction offsets; ``inner_volume`` the area of the wet polygon (closed by the attachment chord) shared
        equally by the flag markers, zero on the cylinder.

    Raises
    ------
    ValueError
        As ``body_markers``.
    """
    body, n_cyl, seg, frac, n_wet = _flag_parts(geom, h, wet_positions)
    cap = body.weights.shape[0]
    w = np.zeros((cap, n_wet))
    rows = n_cyl + np.arange(seg.size)
    w[rows, seg] = 1.0 - frac
    w[rows, seg + 1] = frac
    p = _concrete("wet_positions", wet_positions)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    vol = np.zeros(cap)
    vol[rows] = area / seg.size
    dtype = body.weights.dtype
    return SurfaceKinematics(body=body, interp=jnp.asarray(w, dtype), inner_volume=jnp.asarray(vol, dtype))


def drag_lift(
    record: tuple[Float[Array, "cap 2"], LagrangianBody], geom: TurekHronGeometry, params: Mapping[str, Any]
) -> Float[Array, " 2"]:
    """Return drag and lift of the cylinder plus flag, ``-rho_f sum_k F_k dV_k`` over the active markers.

    Parameters
    ----------
    record : tuple of (Array of shape (cap, 2), LagrangianBody)
        Step force density ``F_k`` of the option b stepper (``DirectForcingSSPRK3.marker_force``) and the marker
        set of that step (``body_markers`` of ``geom``).
    geom : TurekHronGeometry
        Benchmark geometry of the marker set (the force is that of the whole body: cylinder and flag).
    params : Mapping
        ``{"rho_f": fluid density > 0}`` (the Phase 05 model is kinematic: forces per unit mass).

    Returns
    -------
    Array of shape (2,)
        ``(F_D, F_L)`` per unit depth, in the dtype of the force.

    Raises
    ------
    ValueError
        If ``params["rho_f"]`` is not a positive number.

    Notes
    -----
    Steady flow: the inner-fluid inertia term of the moving-body force (Uhlmann 2005) vanishes, so the force on the
    body is the sum of the marker reactions, ``F = -rho_f sum_k F_k Delta V_k``.

    References
    ----------
    - Uhlmann, M. (2005). doi:10.1016/j.jcp.2005.03.017
    - Turek, S. and Hron, J. (2006). doi:10.1007/3-540-34596-5_15
    """
    del geom  # the marker set already encodes the body of the geometry
    rho = float(params["rho_f"])
    if not rho > 0.0:
        raise ValueError(f"drag_lift needs params['rho_f'] > 0, got {rho}")
    force, body = record
    w = jnp.where(body.markers.active, body.weights.astype(force.dtype), jnp.zeros((), force.dtype))
    return -rho * jnp.sum(w[:, None] * force, axis=0)

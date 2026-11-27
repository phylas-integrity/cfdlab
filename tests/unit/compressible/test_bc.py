"""Unit tests of the gas-dynamics ghost-cell boundary condition (contract docs/design/phase-04.md section 5).

Laws checked: mirror (slip-wall) reflection, no-slip face averages, the characteristic far field from the Riemann
invariants ``v_n +- 2 c/(gamma - 1)`` (Thompson 1987 doi:10.1016/0021-9991(87)90041-6; Toro 2009
doi:10.1007/b79761, chapter 3), periodic wrap and transmissive copy. No reference key is used.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import Extrapolate, Periodic, interior
from cfdlab.compressible.bc import (
    CompressibleBC,
    FarField,
    NoSlipWall,
    SlipWall,
    Split,
    StateGhost,
)
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.core.interfaces import Field
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
G = 2
GRID = UniformGrid(shape=(6, 5), lower=(0.0, -1.0), upper=(1.2, 1.5), halo=G)
H0, H1 = 0.2, 0.5
FAR = (1.2, 0.3, -0.2, 0.9)  # subsonic primitive far state (|v| < c = 1.01)


def _prim(shape, seed=3):
    """Return generic admissible primitive data of shape (*shape, D + 2): no symmetry, nonzero means."""
    rng = np.random.default_rng(seed)
    d = len(shape)
    rho = rng.uniform(0.6, 1.4, shape)
    v = 0.2 + rng.uniform(-0.4, 0.4, (*shape, d))
    p = rng.uniform(0.7, 1.3, shape)
    return np.concatenate([rho[..., None], v, p[..., None]], axis=-1)


def _cons(w):
    return np.asarray(primitive_to_conserved(EOS, jnp.asarray(w)))


def _field(u, grid=GRID):
    d = grid.ndim
    names = ("rho", *(f"m_{k}" for k in range(d)), "E")
    return Field(data=jnp.asarray(u), domain=grid, location="cell", names=names)


def _pad(rules, u, grid=GRID, t=0.0, params=None):
    return CompressibleBC(rules=rules, eos=EOS).pad(_field(u, grid), t, params)


U = _cons(_prim((6, 5)))
MIXED = {
    "periodic": ((Periodic(), Periodic()), (Periodic(), Periodic())),
    "walls": ((SlipWall(), NoSlipWall((0.1, -0.2), 1.1)), (NoSlipWall((0.0, 0.0), None), Extrapolate())),
    "farfield": ((FarField(FAR), Extrapolate()), (FarField(FAR), FarField(FAR))),
    "state_split": (
        (StateGhost(lambda x, t, p: jnp.broadcast_to(jnp.asarray(FAR), (*x.shape[:-1], 4))), Extrapolate()),
        (Split(axis=0, at=0.6, below=SlipWall(), above=Extrapolate()), SlipWall()),
    ),
}


def test_kind_and_residual():
    """Ghost family (core interface): kind is "ghost" and residual raises NotImplementedError by design."""
    bc = CompressibleBC(rules=MIXED["walls"], eos=EOS)
    assert bc.kind == "ghost"
    with pytest.raises(NotImplementedError):
        bc.residual(_field(U), 0.0, None)


@pytest.mark.parametrize("case", list(MIXED))
def test_interior_is_input_bitwise(case):
    """Padding extends every axis by g ghost layers and leaves the interior bitwise unchanged (ghost-cell method)."""
    out = _pad(MIXED[case], U)
    assert out.shape == (6 + 2 * G, 5 + 2 * G, 4)
    np.testing.assert_array_equal(np.asarray(interior(out, G, 2)), U)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_periodic_wrap_commutes_with_roll():
    """Periodic padding is the cyclic extension and commutes with cyclic shifts (jnp.roll), bitwise."""
    rules = MIXED["periodic"]
    out = np.asarray(_pad(rules, U))
    i0 = (np.arange(6 + 2 * G) - G) % 6
    i1 = (np.arange(5 + 2 * G) - G) % 5
    np.testing.assert_array_equal(out, U[i0][:, i1])
    for axis, n in ((0, 6), (1, 5)):
        for k in (1, 2, -3):
            rolled = np.asarray(_pad(rules, np.roll(U, k, axis=axis)))
            idx = (np.arange(n + 2 * G) - G - k) % n + G
            np.testing.assert_array_equal(rolled, np.take(out, idx, axis=axis))


def test_slip_wall_mirror_bitwise():
    """SlipWall: ghost j is interior cell j mirrored with the wall-normal momentum negated, bitwise (reflection)."""
    rules = ((SlipWall(), SlipWall()), (Extrapolate(), SlipWall()))
    out = np.asarray(_pad(rules, U))
    f0 = np.array([1.0, -1.0, 1.0, 1.0])
    f1 = np.array([1.0, 1.0, -1.0, 1.0])
    for j in range(G):
        np.testing.assert_array_equal(out[G - 1 - j, G:-G], U[j] * f0)
        np.testing.assert_array_equal(out[G + 6 + j, G:-G], U[5 - j] * f0)
        # Axis 1 pads the already padded extent of axis 0 (corners included).
        np.testing.assert_array_equal(out[:, G + 5 + j], out[:, G + 4 - j] * f1)
        np.testing.assert_array_equal(out[:, G - 1 - j], out[:, G])


def _np_prim(u):
    """Primitive (rho, v, p) and temperature T = p/(rho R) of conserved u, written in NumPy."""
    rho = u[..., 0]
    v = u[..., 1:-1] / rho[..., None]
    p = (GAMMA - 1.0) * (u[..., -1] - 0.5 * rho * np.sum(v * v, axis=-1))
    return rho, v, p, p / rho


@pytest.mark.parametrize("temperature", [1.1, None], ids=["isothermal", "adiabatic"])
def test_no_slip_wall_face_averages(temperature):
    """NoSlipWall: (v_g + v_j)/2 = v_w, p_g = p_j, (T_g + T_j)/2 = T_w (isothermal) or T_g = T_j (adiabatic).

    Face averages at round-off with ``scale = |v_w| + |v_j|`` (velocity) and ``|T_w| + |T_j|`` (temperature),
    ``n_ops = 4`` (contract section 5); ghost j mirrors interior cell j on both sides of axis 0.
    """
    vw = np.array([0.3, -0.2])
    rules = ((NoSlipWall(tuple(vw), temperature), NoSlipWall(tuple(vw), temperature)), (Periodic(), Periodic()))
    out = np.asarray(_pad(rules, U))[:, G:-G]
    for j in range(G):
        for ghost, inner in ((out[G - 1 - j], U[j]), (out[G + 6 + j], U[5 - j])):
            _, vg, pg, tg = _np_prim(ghost)
            _, vi, pi, ti = _np_prim(inner)
            for c in range(2):
                defect = float(np.max(np.abs(0.5 * (vg[:, c] + vi[:, c]) - vw[c])))
                scale = float(np.max(np.abs(vw[c]) + np.abs(vi[:, c])))
                assert_roundoff(defect, scale=scale, n_ops=4, dtype="float64", label=f"v_w[{c}] j={j}")
            defect = float(np.max(np.abs(pg - pi)))
            assert_roundoff(defect, scale=float(np.max(np.abs(ghost[:, -1]))), n_ops=20, dtype="float64", label="p")
            if temperature is None:
                defect = float(np.max(np.abs(tg - ti)))
                assert_roundoff(defect, scale=float(np.max(ti)), n_ops=4, dtype="float64", label=f"T_g = T_j j={j}")
            else:
                defect = float(np.max(np.abs(0.5 * (tg + ti) - temperature)))
                scale = float(np.max(temperature + ti))
                assert_roundoff(defect, scale=scale, n_ops=4, dtype="float64", label=f"T_w j={j}")


def test_far_field_equal_state_returns_it():
    """FarField with the interior equal to the far state returns it (Riemann invariants of Toro 2009, ch. 3).

    Every ghost of every side, ``scale = max |u_inf|``, ``n_ops = 60``.
    """
    u_inf = _cons(np.asarray(FAR))
    u = np.broadcast_to(u_inf, (6, 5, 4))
    rules = ((FarField(FAR), FarField(FAR)), (FarField(FAR), FarField(FAR)))
    out = np.asarray(_pad(rules, u))
    defect = float(np.max(np.abs(out - u_inf)))
    assert_roundoff(defect, scale=float(np.max(np.abs(u_inf))), n_ops=60, dtype="float64", label="far = interior")


def _np_far_field(w_i, w_inf, axis, sgn):
    """Boundary state of the characteristic far field (contract section 5), NumPy; returns (state, branch)."""
    k = 2.0 / (GAMMA - 1.0)
    c_i = np.sqrt(GAMMA * w_i[-1] / w_i[0])
    c_inf = np.sqrt(GAMMA * w_inf[-1] / w_inf[0])
    vn_i, vn_inf = sgn * w_i[1 + axis], sgn * w_inf[1 + axis]
    if vn_i >= c_i:
        return w_i, "supersonic_outflow"
    if vn_inf <= -c_inf:
        return w_inf, "supersonic_inflow"
    r_out, r_in = vn_i + k * c_i, vn_inf - k * c_inf
    vn_b, c_b = 0.5 * (r_out + r_in), 0.25 * (GAMMA - 1.0) * (r_out - r_in)
    src = w_i if vn_b > 0.0 else w_inf
    s_b = src[-1] / src[0] ** GAMMA
    rho_b = (c_b**2 / (GAMMA * s_b)) ** (1.0 / (GAMMA - 1.0))
    w = src.copy()
    w[0], w[1 + axis], w[-1] = rho_b, sgn * vn_b, s_b * rho_b**GAMMA
    return w, "subsonic_outflow" if vn_b > 0.0 else "subsonic_inflow"


FAR_CASES = {
    # (interior primitive, far primitive), velocities along +x; the high side of axis 0 has outward normal +x.
    "subsonic_outflow": ((1.0, 0.3, 0.1, 1.0), (1.1, 0.2, -0.1, 1.2)),
    "subsonic_inflow": ((1.0, -0.3, 0.1, 1.0), (1.1, -0.2, -0.1, 1.2)),
    "supersonic_outflow": ((1.0, 2.0, 0.1, 1.0), (1.1, 0.2, -0.1, 1.2)),
    "supersonic_inflow": ((1.0, 0.1, 0.1, 1.0), (1.1, -2.0, -0.1, 1.2)),
}


@pytest.mark.parametrize("side", ["low", "high"])
@pytest.mark.parametrize("case", list(FAR_CASES))
def test_far_field_branches(case, side):
    """The four sub/supersonic far-field branches against the formulas of contract section 5 in NumPy.

    Riemann invariants ``R_out = v_n,i + 2 c_i/(gamma - 1)``, ``R_in = v_n,inf - 2 c_inf/(gamma - 1)`` along the
    outward normal (Thompson 1987; Toro 2009, ch. 3); the low side sees the mirrored velocities. Every ghost layer
    holds the boundary state; ``scale = max |u_b|``, ``n_ops = 60``.
    """
    w_i, w_inf = (np.asarray(x, np.float64) for x in FAR_CASES[case])
    sgn = 1.0 if side == "high" else -1.0
    w_i, w_inf = w_i * np.array([1.0, sgn, 1.0, 1.0]), w_inf * np.array([1.0, sgn, 1.0, 1.0])
    expected, branch = _np_far_field(w_i, w_inf, 0, sgn)
    assert branch == case
    u = np.broadcast_to(_cons(w_i), (6, 5, 4))
    far = FarField(tuple(float(x) for x in w_inf))
    rules = ((far, far), (Periodic(), Periodic()))
    out = np.asarray(_pad(rules, u))
    ghosts = out[:G] if side == "low" else out[-G:]
    u_b = _cons(expected)
    defect = float(np.max(np.abs(ghosts - u_b)))
    assert_roundoff(defect, scale=float(np.max(np.abs(u_b))), n_ops=60, dtype="float64", label=f"{case} {side}")


def test_split_selects_by_coordinate():
    """Split(axis=0, at=0.6): cells with centre x_0 < 0.6 take SlipWall, the others Extrapolate (bitwise).

    Axis 1 pads the padded extent of axis 0, so the ghost centres x_0 = -0.3, -0.1 (below) and 1.3, 1.5 (above)
    are selected too; ``at`` lies between centres (no tie).
    """
    rules = ((Extrapolate(), Extrapolate()), (Split(axis=0, at=0.6, below=SlipWall(), above=Extrapolate()), SlipWall()))
    out = np.asarray(_pad(rules, U))
    x0 = -0.5 * H0 + H0 * (np.arange(6 + 2 * G) - G + 1)
    f1 = np.array([1.0, 1.0, -1.0, 1.0])
    assert int(np.sum(x0 < 0.6)) == 5
    for i, x in enumerate(x0):
        for j in range(G):
            want = out[i, G + j] * f1 if x < 0.6 else out[i, G]
            np.testing.assert_array_equal(out[i, G - 1 - j], want)


def _coord_state(x, t, params):
    """Primitive state encoding its coordinates: (2 + x_0^2, x_0, x_1, 3 + x_1^2 + k t)."""
    x0, x1 = x[..., 0], x[..., 1]
    return jnp.stack([2.0 + x0 * x0, x0, x1, 3.0 + x1 * x1 + params["k"] * t], axis=-1)


@pytest.mark.parametrize("grid_kind", ["uniform", "stretched"])
def test_state_ghost_receives_ghost_centres(grid_kind):
    """StateGhost: every ghost holds state(x_ghost, t, params) at its ghost-cell centre (contract section 5).

    Ghost centres continue the width of the boundary cell outward; earlier axes include their ghost centres, later
    axes the interior.
    """
    if grid_kind == "uniform":
        grid = GRID
    else:
        grid = StretchedGrid((6, 5), (0.0, -1.0), (1.2, 1.5), ("tanh", "sinh"), (1.5, 1.0), halo=G)
    xc = np.asarray(grid.coordinates("cell"))
    xn = np.asarray(grid.coordinates("node"))
    c0, c1 = xc[:, 0, 0], xc[0, :, 1]
    n0, n1 = xn[:, 0, 0], xn[0, :, 1]

    def ext(c, n):
        lo = c[0] - (np.arange(G)[::-1] + 1) * (n[1] - n[0])
        hi = c[-1] + (np.arange(G) + 1) * (n[-1] - n[-2])
        return np.concatenate([lo, c, hi])

    e0, e1 = ext(c0, n0), ext(c1, n1)
    rule = StateGhost(_coord_state)
    rules = ((rule, Extrapolate()), (Extrapolate(), rule))
    t, params = 0.5, {"k": jnp.asarray(2.0)}
    out = _pad(rules, U, grid=grid, t=t, params=params)
    w = np.asarray(conserved_to_primitive(EOS, out))
    # Axis 0 low ghosts, interior x_1 (axis 1 not yet padded when axis 0 is filled).
    got0 = w[:G, G:-G]
    assert_array_roundoff(got0[..., 1], np.broadcast_to(e0[:G, None], (G, 5)), n_ops=8, dtype="float64", label="x0")
    assert_array_roundoff(got0[..., 2], np.broadcast_to(c1[None, :], (G, 5)), n_ops=8, dtype="float64", label="x1")
    # Axis 1 high ghosts span the padded extent of axis 0.
    got1 = w[:, -G:]
    assert_array_roundoff(got1[..., 1], np.broadcast_to(e0[:, None], (10, G)), n_ops=8, dtype="float64", label="x0'")
    assert_array_roundoff(got1[..., 2], np.broadcast_to(e1[None, -G:], (10, G)), n_ops=8, dtype="float64", label="x1'")
    p_want = 3.0 + e1[None, -G:] ** 2 + 2.0 * t
    assert_array_roundoff(got1[..., 3], np.broadcast_to(p_want, (10, G)), n_ops=20, dtype="float64", label="t, params")


def test_corner_ghosts_filled():
    """Corners exist and are filled axis by axis: Extrapolate copies the corner cell; SlipWall negates both momenta."""
    out = np.asarray(_pad(((Extrapolate(), Extrapolate()), (Extrapolate(), Extrapolate())), U))
    for a, b, src in ((slice(0, G), slice(0, G), U[0, 0]), (slice(-G, None), slice(-G, None), U[-1, -1])):
        np.testing.assert_array_equal(out[a, b], np.broadcast_to(src, (G, G, 4)))
    out = np.asarray(_pad(((SlipWall(), SlipWall()), (SlipWall(), SlipWall())), U))
    flip = np.array([1.0, -1.0, -1.0, 1.0])
    for j0 in range(G):
        for j1 in range(G):
            np.testing.assert_array_equal(out[G - 1 - j0, G - 1 - j1], U[j0, j1] * flip)
            np.testing.assert_array_equal(out[G + 6 + j0, G + 5 + j1], U[5 - j0, 4 - j1] * flip)


def test_three_dimensional_pad():
    """3D: (4, 3, 5) with halo 1 pads to (6, 5, 7); interior bitwise; slip wall on axis 2 negates m_2 bitwise."""
    grid = UniformGrid(shape=(4, 3, 5), lower=(0.0, 0.0, 0.0), upper=(1.0, 0.75, 1.25), halo=1)
    u = _cons(_prim((4, 3, 5), seed=5))
    far = (1.0, 0.1, 0.2, -0.1, 1.0)
    rules = (
        (Periodic(), Periodic()),
        (FarField(far), NoSlipWall((0.0, 0.1, 0.0), 1.0)),
        (SlipWall(), Split(axis=0, at=0.5, below=SlipWall(), above=Extrapolate())),
    )
    out = np.asarray(_pad(rules, u, grid=grid))
    assert out.shape == (6, 5, 7, 5)
    np.testing.assert_array_equal(np.asarray(interior(jnp.asarray(out), 1, 3)), u)
    np.testing.assert_array_equal(out[:, :, 0], out[:, :, 1] * np.array([1.0, 1.0, 1.0, -1.0, 1.0]))
    assert bool(np.all(np.isfinite(out)))


GENERIC_RULES = (
    (NoSlipWall((0.1, -0.2), 1.1), FarField(FAR)),
    (Split(axis=0, at=0.6, below=SlipWall(), above=FarField(FAR)), NoSlipWall((0.0, 0.0), None)),
)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit(dtype):
    """Dtype-generic: float32 stays float32, float64 stays float64; jit equals eager at round-off."""
    dname = str(np.dtype(dtype))
    bc = CompressibleBC(rules=GENERIC_RULES, eos=EOS)
    f = _field(jnp.asarray(U, dtype=dtype))
    eager = bc.pad(f, 0.0, None)
    jitted = eqx.filter_jit(lambda b, x: b.pad(x, 0.0, None))(bc, f)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=60, dtype=dname, label=f"{dname} jit")


def test_vmap_batch():
    """Batch via vmap over a leading axis equals the per-state pad (shape contract with a leading batch axis)."""
    bc = CompressibleBC(rules=GENERIC_RULES, eos=EOS)
    u = jnp.asarray(U)
    batch = jax.jit(jax.vmap(lambda x: bc.pad(_field(x), 0.0, None)))(jnp.stack([u, 1.1 * u]))
    assert batch.shape == (2, 10, 9, 4)
    single = jax.jit(lambda x: bc.pad(_field(x), 0.0, None))
    for k, x in enumerate((u, 1.1 * u)):
        assert_array_roundoff(batch[k], single(x), n_ops=60, dtype="float64", label=f"vmap {k}")


def test_no_retracing():
    """Static rules: repeated pads with equal shapes trace once."""
    bc = CompressibleBC(rules=GENERIC_RULES, eos=EOS)

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(x):
        return bc.pad(_field(x), 0.0, None)

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.asarray(U) * (1.0 + 0.05 * k))


@pytest.mark.slow  # 18.6 s measured on the loaded machine
def test_check_grads():
    """Index copies, sign flips and the smooth branches of the far field: check_grads (fwd and rev, order 1)."""
    bc = CompressibleBC(rules=GENERIC_RULES, eos=EOS)
    check_grads(lambda x: bc.pad(_field(jnp.asarray(x)), 0.0, None), (jnp.asarray(U),), order=1, modes=["fwd", "rev"])


def test_int_coerced():
    """Static float configuration: int input is coerced with float()."""
    w = NoSlipWall((0, 1), 2)
    assert all(isinstance(v, float) for v in w.velocity)
    assert isinstance(w.temperature, float)
    assert NoSlipWall((0.0, 0.0), None).temperature is None
    assert all(isinstance(v, float) for v in FarField((1, 0, 0, 1)).state)
    assert isinstance(Split(axis=0, at=1, below=SlipWall(), above=SlipWall()).at, float)


INVALID = {
    "rule_pairs_vs_grid": (lambda: _pad(((Periodic(), Periodic()),), U), "rule pairs"),
    "periodic_one_side": (
        lambda: CompressibleBC(rules=((Periodic(), SlipWall()), (SlipWall(), SlipWall())), eos=EOS),
        "Periodic",
    ),
    "no_slip_velocity_length": (
        lambda: _pad(((NoSlipWall((0.0,), 1.0), SlipWall()), (SlipWall(), SlipWall())), U),
        "velocity",
    ),
    "no_slip_temperature_zero": (lambda: NoSlipWall((0.0, 0.0), 0.0), "temperature"),
    "no_slip_temperature_negative": (lambda: NoSlipWall((0.0, 0.0), -1.0), "temperature"),
    "far_field_rho": (lambda: FarField((0.0, 0.1, 0.0, 1.0)), "rho"),
    "far_field_p": (lambda: FarField((1.0, 0.1, 0.0, -1.0)), "p"),
    "split_same_axis": (
        lambda: CompressibleBC(
            rules=((Split(axis=0, at=0.5, below=SlipWall(), above=SlipWall()), SlipWall()), (SlipWall(), SlipWall())),
            eos=EOS,
        ),
        "Split.axis",
    ),
    "split_outside_grid": (
        lambda: CompressibleBC(
            rules=((SlipWall(), SlipWall()), (Split(axis=2, at=0.5, below=SlipWall(), above=SlipWall()), SlipWall())),
            eos=EOS,
        ),
        "Split.axis",
    ),
    "periodic_axis_shorter_than_halo": (
        lambda: _pad(
            ((Periodic(), Periodic()), (SlipWall(), SlipWall())),
            U[:1],
            grid=UniformGrid(shape=(1, 5), lower=(0.0, -1.0), upper=(1.2, 1.5), halo=G),
        ),
        "shorter",
    ),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Section 2.3 rules of CompressibleBC raise ValueError with a message naming the offending value."""
    build, msg = INVALID[rule]
    with pytest.raises(ValueError, match=msg):
        build()

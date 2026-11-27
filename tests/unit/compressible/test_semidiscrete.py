"""Unit tests of the multi-D semi-discrete finite-volume engine (contract docs/design/phase-04.md section 8).

Laws checked: the conservative dimension-by-dimension update ``du/dt = -sum_d (G^d_{k+1} - G^d_k)/dx_d`` with
``G^d = P_d F(law, u^-, u^+) - F_v^d`` (LeVeque 2002 doi:10.1017/CBO9780511791253, chapters 4 and 19), against an
independent per-line loop written here; reduction to the 1D scheme (``FiniteVolume1D`` with ``Euler1D``) for data
constant along axis 1; telescoping ``sum vol rhs = 0`` on periodic grids; free-stream preservation; the time-step
rate and operation counts of section 2.2. No reference key is used.
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.compressible.bc import CompressibleBC, NoSlipWall, SlipWall
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D
from cfdlab.compressible.positivity import ZhangShuLimiter
from cfdlab.compressible.semidiscrete import VISCOUS_OPS_PER_FACE, FiniteVolumeND
from cfdlab.compressible.viscous import ViscousFlux
from cfdlab.core.interfaces import Field
from cfdlab.fv.laws import Euler1D
from cfdlab.fv.reconstruction.constant import PiecewiseConstant, cells
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.limiters import VanLeer
from cfdlab.fv.reconstruction.linear import UpwindLinear
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5JS, WENO5Z
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.fv.semidiscrete import OPS_PER_FACE, FiniteVolume1D
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit
SLOW = pytest.mark.slow  # cases measured at 10-20 s on the loaded machine (compile of the jitted rhs)

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
LAWS = {2: EulerSweep2D(eos=EOS), 3: EulerSweep3D(eos=EOS)}
LOWER, UPPER = (0.1, -0.3, 0.2), (1.1, 0.9, 1.0)
RECONSTRUCTIONS = {
    "pc": PiecewiseConstant(),
    "upwind1": UpwindLinear(1),
    "upwind3": UpwindLinear(3),
    "upwind5": UpwindLinear(5),
    "muscl_vanleer": MUSCL(VanLeer()),
    "eno2": ENO(2),
    "eno3": ENO(3),
    "weno5js": WENO5JS(1e-6),
    "weno5z": WENO5Z(1e-40, 1),
}


def _grid(shape, g, stretched=False):
    d = len(shape)
    if stretched:
        maps = ("tanh", "sinh", "tanh")[:d]
        return StretchedGrid(shape, LOWER[:d], UPPER[:d], maps, (1.2, 1.5, 0.8)[:d], halo=g)
    return UniformGrid(shape, LOWER[:d], UPPER[:d], halo=g)


def _periodic(d):
    return CompressibleBC(rules=tuple((Periodic(), Periodic()) for _ in range(d)), eos=EOS)


def _state(shape, seed=0, dtype=jnp.float64, amp=1.0):
    """Return generic admissible conserved data: rho, p in [0.8, 1.2] (times amp), |v_d| <= 0.5, no symmetry."""
    rng = np.random.default_rng(seed)
    d = len(shape)
    rho = 1.0 + 0.2 * amp * rng.uniform(-1.0, 1.0, shape)
    v = 0.5 * amp * rng.uniform(-1.0, 1.0, (*shape, d))
    p = 1.0 + 0.2 * amp * rng.uniform(-1.0, 1.0, shape)
    w = np.concatenate([rho[..., None], v, p[..., None]], axis=-1)
    return primitive_to_conserved(EOS, jnp.asarray(w, dtype=dtype))


def _fv(shape, recon, *, flux=None, stretched=False, bc=None, variables="primitive", viscous=None, positivity=None):
    d = len(shape)
    return FiniteVolumeND(
        law=LAWS[d],
        reconstruction=recon,
        flux=HLLC() if flux is None else flux,
        grid=_grid(shape, recon.halo, stretched),
        bc=_periodic(d) if bc is None else bc,
        variables=variables,
        viscous=viscous,
        positivity=positivity,
    )


RHS = eqx.filter_jit(lambda fv, u: fv.rhs(u, 0.0, None))  # jit equals eager: test_dtype_jit_vmap
SWEEP = eqx.filter_jit(lambda fv, w, d: fv.sweep_fluxes(w, d))
ACTIVITY = eqx.filter_jit(lambda fv, u: fv.positivity_activity(u, 0.0, None))


def _perm(d, ndim):
    p = list(range(ndim + 2))
    p[1], p[1 + d] = p[1 + d], p[1]
    return p


def _line_flux(fv, line):
    """1D scheme on one line in the sweep frame: primitive map, reconstruction, limiter, numerical flux."""
    law = fv.law
    q = law.to_primitive(line) if fv.variables == "primitive" else line
    wm, wp = fv.reconstruction(q)
    if fv.variables == "primitive":
        wm, wp = law.from_primitive(wm), law.from_primitive(wp)
    if fv.positivity is not None:
        wm, wp, _ = fv.positivity(law, cells(line, fv.grid.halo, 0), wm, wp)
    return fv.flux(law, wm, wp)


def _loop_fluxes(fv, u):
    """Face fluxes ``G^d`` per axis by an explicit loop over the lines of the padded state (one 1D call per line)."""
    grid, law, g = fv.grid, fv.law, fv.grid.halo
    dim, n = grid.ndim, grid.shape
    w = fv.bc.pad(Field(data=u, domain=grid, location="cell", names=law.names), 0.0, None)
    widths = tuple(jnp.asarray(x, u.dtype) for x in fv.widths())
    out = []
    for d in range(dim):
        perm = _perm(d, dim)
        shape_f = tuple(n[e] + 1 if e == d else n[e] for e in range(dim))
        gd = np.zeros((*shape_f, dim + 2))
        fvis = None
        if fv.viscous is not None:
            fvis = np.asarray(fv.viscous.face_flux(conserved_to_primitive(EOS, w), widths, d, g))
        line_flux = jax.jit(lambda line: _line_flux(fv, line))  # one compile per axis, one call per line
        for idx in itertools.product(*(range(n[e]) for e in range(dim) if e != d)):
            it = iter(idx)
            sel = tuple(slice(None) if e == d else g + next(it) for e in range(dim))
            f = np.asarray(line_flux(w[sel][:, perm]))[:, perm]
            it = iter(idx)
            fsel = tuple(slice(None) if e == d else next(it) for e in range(dim))
            gd[fsel] = f if fvis is None else f - fvis[fsel]
        out.append(gd)
    return out


def _loop_rhs(fv, u):
    """``-sum_d (G^d_{k+1} - G^d_k)/dx_d`` cell by cell, axis contributions summed in the order 0, 1, 2."""
    gs = _loop_fluxes(fv, u)
    widths = [np.asarray(x, np.float64) for x in fv.widths()]
    n = fv.grid.shape
    rhs = np.zeros((*n, fv.grid.ndim + 2))
    for cell in itertools.product(*(range(m) for m in n)):
        for d, gd in enumerate(gs):
            hi = tuple(c + 1 if e == d else c for e, c in enumerate(cell))
            rhs[cell] = rhs[cell] - (gd[hi] - gd[cell]) / widths[d][cell[d]]
    return rhs, gs


def _vacuumish(shape, seed=3):
    """Strong rarefactions: rho in [1e-3, 1] (log-uniform), |v_d| <= 3, p near 1e-3 (activates Zhang-Shu)."""
    rng = np.random.default_rng(seed)
    d = len(shape)
    rho = 10.0 ** rng.uniform(-3.0, 0.0, shape)
    v = 3.0 * rng.uniform(-1.0, 1.0, (*shape, d))
    p = 1e-3 * (1.0 + 0.5 * rng.uniform(-1.0, 1.0, shape))
    return primitive_to_conserved(EOS, jnp.asarray(np.concatenate([rho[..., None], v, p[..., None]], axis=-1)))


def _assert_matches_loop(fv, u, label):
    got = np.asarray(RHS(fv, u))
    want, gs = _loop_rhs(fv, u)
    min_dx = min(float(np.min(np.asarray(x))) for x in fv.widths())
    scale = 2.0 * max(float(np.max(np.abs(gd))) for gd in gs) / min_dx
    assert got.shape == want.shape
    assert_roundoff(float(np.max(np.abs(got - want))), scale=scale, n_ops=OPS_PER_FACE, dtype="float64", label=label)


@pytest.mark.parametrize("name", sorted(RECONSTRUCTIONS))
def test_rhs_matches_loop_reference(name):
    """Conservative update ``-sum_d (G_{k+1} - G_k)/dx_d`` equals the per-line loop for every reconstruction (HLLC).

    2D periodic ``(7, 6)`` grid, primitive reconstruction, generic data; scale ``2 max|G| / min dx``,
    ``n_ops = OPS_PER_FACE``.
    """
    fv = _fv((7, 6), RECONSTRUCTIONS[name])
    _assert_matches_loop(fv, _state((7, 6), seed=1), f"rhs vs loop {name}")


def _variant(name):
    m = MUSCL(VanLeer())
    if name == "3d_muscl_hllc":
        return _fv((5, 4, 4), m), _state((5, 4, 4), seed=2)
    if name == "2d_stretched_viscous_noslip":
        bc = CompressibleBC(rules=((Periodic(), Periodic()), (NoSlipWall((0.2, 0.0), None),) * 2), eos=EOS)
        vf = ViscousFlux(eos=EOS, mu=0.05, prandtl=0.7)
        return _fv((7, 6), m, stretched=True, bc=bc, viscous=vf), _state((7, 6), seed=4)
    if name == "3d_stretched_viscous_slip":
        bc = CompressibleBC(
            rules=((SlipWall(), SlipWall()), (Periodic(), Periodic()), (SlipWall(), SlipWall())), eos=EOS
        )
        vf = ViscousFlux(eos=EOS, mu=0.05, prandtl=0.7)
        return _fv((4, 5, 4), m, stretched=True, bc=bc, viscous=vf), _state((4, 5, 4), seed=5)
    if name == "2d_positivity_conservative":
        fv = _fv((7, 6), m, variables="conservative", positivity=ZhangShuLimiter(1e-13))
        return fv, _vacuumish((7, 6))
    return _fv((7, 6), UpwindLinear(3), flux=Rusanov(), variables="conservative"), _state((7, 6), seed=6)


VARIANTS = [
    "3d_muscl_hllc",
    pytest.param("2d_stretched_viscous_noslip", marks=SLOW),
    pytest.param("3d_stretched_viscous_slip", marks=SLOW),
    "2d_positivity_conservative",
    "2d_rusanov_conservative",
]


@pytest.mark.parametrize("name", VARIANTS)
def test_rhs_matches_loop_reference_variants(name):
    """The same conservative update with 3D grids, stretched widths, viscous fluxes, walls and the Zhang-Shu limiter.

    Scale ``2 max|G| / min dx`` (``G`` inviscid minus viscous), ``n_ops = OPS_PER_FACE``.
    """
    fv, u = _variant(name)
    if fv.positivity is not None:
        assert int(ACTIVITY(fv, u)) > 0  # the limiter path is exercised
    _assert_matches_loop(fv, u, f"rhs vs loop {name}")


def test_reduces_to_fv1d():
    """Data constant along axis 1 with ``m_2 = 0`` evolve like ``FiniteVolume1D`` with ``Euler1D`` (rhs and SSPRK3).

    Dimension-by-dimension consistency (section 8): the axis-1 sweep differences equal fluxes, and the axis-0 sweep is
    the 1D scheme on ``(rho, m_1, E)``. Three SSPRK3 steps (Shu and Osher 1988) of ``dt = 0.02`` written here;
    ``assert_array_roundoff`` with ``n_ops = 3 x 3 x OPS_PER_FACE`` (scale ``max |1D state|``).
    """
    n0, n1 = 12, 5
    rng = np.random.default_rng(7)
    rho = 1.0 + 0.2 * rng.uniform(-1, 1, n0)
    v = 0.5 * rng.uniform(-1, 1, n0)
    p = 1.0 + 0.2 * rng.uniform(-1, 1, n0)
    w1 = jnp.asarray(np.stack([rho, v, p], axis=-1))
    u1 = primitive_to_conserved(EOS, w1)
    w2 = np.stack([rho, v, np.zeros(n0), p], axis=-1)
    u2 = primitive_to_conserved(EOS, jnp.asarray(np.broadcast_to(w2[:, None, :], (n0, n1, 4))))
    recon = MUSCL(VanLeer())
    fv2 = _fv((n0, n1), recon)
    g1 = UniformGrid((n0,), LOWER[:1], UPPER[:1], halo=2)
    fv1 = FiniteVolume1D(
        Euler1D(GAMMA), recon, HLLC(), g1, GhostBC(rules=((Periodic(), Periodic()),), order=2), "primitive"
    )
    r2, r1 = np.asarray(RHS(fv2, u2)), np.asarray(fv1.rhs(u1, 0.0, None))
    assert np.all(r2[..., 2] == 0.0)
    for j in range(n1):
        assert_array_roundoff(r2[:, j][:, [0, 1, 3]], r1, n_ops=OPS_PER_FACE, dtype="float64", label="rhs 2D vs 1D")

    def ssprk3(f, u, dt):
        a = u + dt * f(u)
        b = 0.75 * u + 0.25 * (a + dt * f(a))
        return u / 3.0 + 2.0 / 3.0 * (b + dt * f(b))

    f2, f1 = jax.jit(lambda q: fv2.rhs(q, 0.0, None)), jax.jit(lambda q: fv1.rhs(q, 0.0, None))
    for _ in range(3):
        u2, u1 = ssprk3(f2, u2, 0.02), ssprk3(f1, u1, 0.02)
    for j in range(n1):
        assert_array_roundoff(
            np.asarray(u2)[:, j][:, [0, 1, 3]], u1, n_ops=9 * OPS_PER_FACE, dtype="float64", label="SSPRK3 2D vs 1D"
        )


TELESCOPE = {
    "2d_uniform": lambda: (_fv((8, 6), MUSCL(VanLeer())), _state((8, 6), seed=8)),
    "2d_stretched_viscous": lambda: (
        _fv((8, 6), MUSCL(VanLeer()), stretched=True, viscous=ViscousFlux(eos=EOS, mu=0.05, prandtl=0.7)),
        _state((8, 6), seed=9),
    ),
    "3d_uniform": lambda: (_fv((4, 5, 4), WENO5Z(1e-40, 1)), _state((4, 5, 4), seed=10)),
}


@pytest.mark.parametrize("name", ["2d_uniform", "2d_stretched_viscous", "3d_uniform"])
def test_telescoping_periodic(name):
    """Conservation by construction: ``sum_cells vol rhs = 0`` per component on a periodic grid (telescoping).

    Scale ``sum_d sum_cells (vol/dx_d)(|G_{k+1}| + |G_k|)`` (summed term magnitudes), ``n_ops = 2 n_cells``.
    """
    fv, u = TELESCOPE[name]()
    vol = np.asarray(fv.volumes())
    total = np.sum(vol[..., None] * np.asarray(RHS(fv, u)), axis=tuple(range(vol.ndim)))
    padded = fv.bc.pad(Field(data=u, domain=fv.grid, location="cell", names=fv.law.names), 0.0, None)
    widths = [np.asarray(x) for x in fv.widths()]
    scale = np.zeros(fv.grid.ndim + 2)
    for d in range(fv.grid.ndim):
        gd = np.abs(np.asarray(SWEEP(fv, padded, d)))
        n = fv.grid.shape[d]
        shape = [1] * vol.ndim
        shape[d] = n
        w = (vol / widths[d].reshape(shape))[..., None]
        lo, hi = np.take(gd, np.arange(n), axis=d), np.take(gd, np.arange(1, n + 1), axis=d)
        scale += np.sum(w * (lo + hi), axis=tuple(range(vol.ndim)))
    n_cells = int(np.prod(fv.grid.shape))
    for c in range(fv.grid.ndim + 2):
        assert_roundoff(float(total[c]), scale=float(scale[c]), n_ops=2 * n_cells, dtype="float64", label=f"{name} {c}")


@pytest.mark.parametrize("stretched", [False, True])
def test_free_stream(stretched):
    """Free-stream preservation: a uniform state has ``rhs = 0`` on any tensor-product grid (equal face fluxes).

    Viscous flux on (zero for a uniform state); scale ``2 max |f(u)| / min dx``, ``n_ops = OPS_PER_FACE``.
    """
    vf = ViscousFlux(eos=EOS, mu=0.05, prandtl=0.7)
    fv = _fv((6, 5, 4), MUSCL(VanLeer()), stretched=stretched, viscous=vf)
    u = jnp.broadcast_to(primitive_to_conserved(EOS, jnp.array([1.2, 0.3, -0.4, 0.2, 0.9])), (6, 5, 4, 5))
    r = np.asarray(RHS(fv, u))
    fmax = float(np.max(np.abs(np.asarray(LAWS[3].flux(u[0, 0, 0])))))
    min_dx = min(float(np.min(np.asarray(x))) for x in fv.widths())
    assert_roundoff(
        float(np.max(np.abs(r))), scale=2 * fmax / min_dx, n_ops=OPS_PER_FACE, dtype="float64", label="free stream"
    )


def test_widths_volumes_totals_hand_values():
    """Uniform widths are ``spacing[d]``; stretched widths are node differences of ``grid.map(i/n_d, d)``.

    ``volumes = prod_d dx_d``; ``totals = sum_cells vol u`` (hand values on a ``(4, 2)`` unit square).
    """
    fv = FiniteVolumeND(
        LAWS[2],
        PiecewiseConstant(),
        HLLC(),
        UniformGrid((4, 2), (0, 0), (1, 1), 1),
        _periodic(2),
        "primitive",
        None,
        None,
    )
    wx, wy = (np.asarray(x) for x in fv.widths())
    assert wx.tolist() == [0.25] * 4
    assert wy.tolist() == [0.5] * 2
    assert np.asarray(fv.volumes()).tolist() == [[0.125, 0.125]] * 4
    u = jnp.broadcast_to(jnp.array([1.0, 2.0, 3.0, 4.0]), (4, 2, 4))
    assert np.asarray(fv.totals(u)).tolist() == [1.0, 2.0, 3.0, 4.0]
    fs = _fv((6, 5), PiecewiseConstant(), stretched=True)
    for d, n in enumerate((6, 5)):
        nodes = np.asarray(fs.grid.map(jnp.arange(n + 1) / n, d))
        assert np.array_equal(np.asarray(fs.widths()[d]), np.diff(nodes))
    vol = np.asarray(fs.volumes())
    assert vol.shape == (6, 5)
    assert_array_roundoff(
        vol,
        np.outer(np.diff(np.asarray(fs.grid.map(jnp.arange(7) / 6, 0))), np.asarray(fs.widths()[1])),
        n_ops=1,
        dtype="float64",
        label="stretched volumes",
    )


@pytest.mark.parametrize(
    ("shape", "viscous", "expected"),
    [((16, 16), False, 652800), ((4, 4, 4), False, 360000), ((16, 16), True, 1305600), ((4, 4, 4), True, 720000)],
)
def test_ops_per_step(shape, viscous, expected):
    """``ops_per_step = 3 n_faces (D + 2)(OPS_PER_FACE + VISCOUS_OPS_PER_FACE [NS])`` (section 2.2 hand values)."""
    vf = ViscousFlux(eos=EOS, mu=0.01, prandtl=0.7) if viscous else None
    fv = _fv(shape, MUSCL(VanLeer()), viscous=vf)
    assert VISCOUS_OPS_PER_FACE == 100
    assert fv.ops_per_step() == expected


def test_rate_hand_value():
    """Rest state ``rho = p = 1`` on a ``(4, 2)`` unit square: ``rate = c (1/dx_0 + 1/dx_1) + 2 nu_eff sum dx^-2``.

    ``c = sqrt(1.4)``; with ``mu = 0.1``, ``Pr = 0.7``: ``nu_eff = max(4/3, gamma/Pr) mu/rho = 0.2``, viscous part
    ``2 x 0.2 x (16 + 4) = 8``.
    """
    grid = UniformGrid((4, 2), (0, 0), (1, 1), 1)
    u = jnp.broadcast_to(primitive_to_conserved(EOS, jnp.array([1.0, 0.0, 0.0, 1.0])), (4, 2, 4))
    for vf, extra in ((None, 0.0), (ViscousFlux(eos=EOS, mu=0.1, prandtl=0.7), 8.0)):
        fv = FiniteVolumeND(LAWS[2], PiecewiseConstant(), HLLC(), grid, _periodic(2), "primitive", vf, None)
        want = 6.0 * np.sqrt(1.4) + extra
        assert_roundoff(float(fv.rate(u)) - want, scale=want, n_ops=20, dtype="float64", label="rate hand value")


@pytest.mark.parametrize("viscous", [False, True])
def test_rate_formula_stretched(viscous):
    """``rate = max_cells(sum_d (|v_d| + c)/dx_d + 2 nu_eff sum_d dx_d^-2)`` (section 2.2) on stretched widths."""
    vf = ViscousFlux(eos=EOS, mu=0.03, prandtl=0.72) if viscous else None
    fv = _fv((7, 6, 5), PiecewiseConstant(), stretched=True, viscous=vf)
    u = _state((7, 6, 5), seed=11)
    w = np.asarray(conserved_to_primitive(EOS, u))
    c = np.sqrt(GAMMA * w[..., -1] / w[..., 0])
    dx = np.meshgrid(*(np.asarray(x) for x in fv.widths()), indexing="ij")
    r = sum((np.abs(w[..., 1 + d]) + c) / dx[d] for d in range(3))
    if viscous:
        nu = max(4.0 / 3.0, GAMMA / 0.72) * 0.03 / w[..., 0]
        r = r + 2.0 * nu * sum(1.0 / x**2 for x in dx)
    want = float(np.max(r))
    assert_roundoff(float(fv.rate(u)) - want, scale=want, n_ops=40, dtype="float64", label="rate stretched")


def test_positivity_activity():
    """Zhang-Shu activity: 0 on smooth admissible data, > 0 on strong rarefaction data (negative control)."""
    fv = _fv((7, 6), MUSCL(VanLeer()), variables="conservative", positivity=ZhangShuLimiter(1e-13))
    x = np.asarray(fv.grid.coordinates("cell"))
    smooth = jnp.stack(
        [1 + 0.1 * np.sin(2 * np.pi * x[..., 0]), 0.1 + 0 * x[..., 0], 0.2 + 0 * x[..., 0], 2.5 + 0 * x[..., 0]],
        axis=-1,
    )
    a0 = ACTIVITY(fv, smooth)
    assert a0.dtype == jnp.int32 or a0.dtype == jnp.int64
    assert int(a0) == 0
    assert int(ACTIVITY(fv, _vacuumish((7, 6)))) > 0
    off = _fv((7, 6), MUSCL(VanLeer()))
    assert int(off.positivity_activity(_vacuumish((7, 6)), 0.0, None)) == 0  # no limiter configured


def _invalid(rule):
    m, g2 = MUSCL(VanLeer()), _grid((6, 5), 2)
    bc2 = _periodic(2)
    if rule == "grid_ndim_1":
        return FiniteVolumeND(LAWS[2], m, HLLC(), _grid((6,), 2), bc2, "primitive", None, None)
    if rule == "grid_type":
        return FiniteVolumeND(LAWS[2], m, HLLC(), "grid", bc2, "primitive", None, None)
    if rule == "halo_mismatch":
        return FiniteVolumeND(LAWS[2], m, HLLC(), _grid((6, 5), 1), bc2, "primitive", None, None)
    if rule == "law_ncomp":
        return FiniteVolumeND(LAWS[3], m, HLLC(), g2, bc2, "primitive", None, None)
    if rule == "bc_type":
        bc = GhostBC(rules=((Periodic(), Periodic()),) * 2, order=2)
        return FiniteVolumeND(LAWS[2], m, HLLC(), g2, bc, "primitive", None, None)
    if rule == "positivity_primitive":
        return FiniteVolumeND(LAWS[2], m, HLLC(), g2, bc2, "primitive", None, ZhangShuLimiter(1e-13))
    return FiniteVolumeND(
        LAWS[2], WENO5Z(1e-40, 1), HLLC(), _grid((6, 5), 3), bc2, "conservative", None, ZhangShuLimiter(1e-13)
    )


INVALID = [
    "grid_ndim_1",
    "grid_type",
    "halo_mismatch",
    "law_ncomp",
    "bc_type",
    "positivity_primitive",
    "positivity_reconstruction",
]


@pytest.mark.parametrize("rule", INVALID)
def test_invalid_config_raises(rule):
    """Section 2.3 rules of ``FiniteVolumeND``; the typecheck hook may reject a wrongly typed field first."""
    with pytest.raises((ValueError, TypeCheckError)):
        _invalid(rule)


@pytest.mark.slow  # 24-53 s measured on the loaded machine (eager rhs dispatch)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Dtype-generic: float32 stays float32 (rhs, rate, totals, sweep fluxes); jit equals eager; vmap equals the loop.

    Round-off ``n_ops = OPS_PER_FACE`` with scale ``max |rhs|``; float32 against float64 with ``n_ops = 10^3``.
    """
    dname = str(np.dtype(dtype))
    fv = _fv((6, 5), MUSCL(VanLeer()), stretched=True, viscous=ViscousFlux(eos=EOS, mu=0.05, prandtl=0.7))
    u = _state((6, 5), seed=12, dtype=dtype)
    eager = fv.rhs(u, 0.0, None)
    jitted = eqx.filter_jit(lambda m, q: m.rhs(q, 0.0, None))(fv, u)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == (6, 5, 4)
    assert fv.rate(u).dtype == dtype
    assert fv.totals(u).dtype == dtype
    assert fv.totals(u).shape == (4,)
    padded = fv.bc.pad(Field(data=u, domain=fv.grid, location="cell", names=fv.law.names), 0.0, None)
    assert fv.sweep_fluxes(padded, 1).dtype == dtype
    assert fv.sweep_fluxes(padded, 1).shape == (6, 6, 4)
    assert_array_roundoff(jitted, eager, n_ops=OPS_PER_FACE, dtype=dname, label=f"{dname} jit vs eager")
    batch = jax.vmap(lambda q: fv.rhs(q, 0.0, None))(jnp.stack([u, 1.1 * u]))
    assert batch.shape == (2, 6, 5, 4)
    assert_array_roundoff(batch[1], RHS(fv, 1.1 * u), n_ops=OPS_PER_FACE, dtype=dname, label="vmap")
    if dtype == jnp.float32:
        ref = RHS(fv, u.astype(jnp.float64))
        assert_array_roundoff(eager, ref, n_ops=1000, dtype=dname, label="float32 vs float64")


def test_no_retracing():
    """Static configuration: repeated jitted ``rhs`` calls with equal shapes trace once."""
    fv = _fv((6, 5), MUSCL(VanLeer()))

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(q):
        return fv.rhs(q, 0.0, None)

    fj = jax.jit(f)
    for k in range(3):
        fj(_state((6, 5), seed=20 + k))
    assert eqx.debug.get_num_traces(f) == 1


@pytest.mark.slow  # 14.9 s measured on the loaded machine
def test_check_grads():
    """Piecewise smooth composition (generic data, away from switches): ``check_grads`` fwd and rev, order 1."""
    fv = _fv((4, 4), PiecewiseConstant(), viscous=ViscousFlux(eos=EOS, mu=0.05, prandtl=0.7))
    u = _state((4, 4), seed=13)
    check_grads(lambda q: fv.rhs(jnp.asarray(q), 0.0, None), (u,), order=1, modes=["fwd", "rev"])

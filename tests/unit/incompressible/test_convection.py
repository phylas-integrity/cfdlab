"""Unit tests of cfdlab.incompressible.convection (contract docs/design/phase-05.md sections 4.3 and 11 item 3).

Second-order staggered convection forms of Morinishi et al. (1998), doi:10.1006/jcph.1998.5962, on the MAC
grid of Harlow and Welch (1965), doi:10.1063/1.1761178: hand values, an independent np.roll transcription,
the energy and momentum identities, summation by parts of the viscous operator, design order 2, wall faces,
and the D4 checklist (dtype, jit, vmap, check_grads, retracing, invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import NoSlip, Periodic
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.field import make_field
from cfdlab.fd.mac import mac_curl_potential
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.convection import mac_convection, mac_enstrophy, mac_viscous
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

FORMS = ("divergence", "advective", "skew")


def _grid(shape, periodic, upper=None, halo=1):
    upper = tuple(1.0 for _ in shape) if upper is None else upper
    return StaggeredGrid(shape=shape, lower=(0.0,) * len(shape), upper=upper, periodic=periodic, halo=halo)


def _periodic_bc(ndim):
    return StaggeredVelocityBC(rules=tuple((Periodic(), Periodic()) for _ in range(ndim)), order=2)


def _weights(g):
    """Weight prod h on unknown faces, zero on wall boundary faces (section 2.2)."""
    w = math.prod(g.spacing)
    out = []
    for d in range(g.ndim):
        a = np.full(g.measure(("face0", "face1", "face2")[d]).shape, w)
        if not g.periodic[d]:
            a[(slice(None),) * d + (0,)] = 0.0
            a[(slice(None),) * d + (-1,)] = 0.0
        out.append(a)
    return out


def _inner(g, a, b):
    return float(sum(np.sum(w * np.asarray(x) * np.asarray(y)) for w, x, y in zip(_weights(g), a, b, strict=True)))


def _inner_abs(g, a, b):
    return float(
        sum(np.sum(np.abs(w * np.asarray(x) * np.asarray(y))) for w, x, y in zip(_weights(g), a, b, strict=True))
    )


def _random(g, seed, dtype=jnp.float64):
    keys = jax.random.split(jax.random.key(seed), g.ndim)
    return tuple(
        jax.random.normal(k, g.measure(("face0", "face1", "face2")[d]).shape, dtype) for d, k in enumerate(keys)
    )


def _solenoidal(g, seed):
    """Discretely divergence-free velocity, the MAC curl of a random node streamfunction (2D)."""
    psi = jax.random.normal(jax.random.key(seed), g.measure("node").shape, jnp.float64)
    u, v = mac_curl_potential(make_field(psi[..., None], g, "node", ("psi",)))
    return (u.data[..., 0], v.data[..., 0])


def _pad(g, u, bc=None):
    bc = _periodic_bc(g.ndim) if bc is None else bc
    return bc.pad_velocity(u, g, 0.0, None)


def _roll_reference(u, g, form):
    """Independent np.roll transcription of the Morinishi forms on a fully periodic 2D grid."""
    (h0, h1), (a, b) = g.spacing, (np.asarray(u[0]), np.asarray(u[1]))
    h = (h0, h1)
    comps = (a, b)
    out = []
    for d in range(2):
        ud = comps[d]
        div = np.zeros_like(ud)
        adv = np.zeros_like(ud)
        for k in range(2):
            uk = comps[k]
            if k == d:
                bar_hi = 0.5 * (ud + np.roll(ud, -1, d))  # center i + 1/2
                bar_lo = np.roll(bar_hi, 1, d)
                div += (bar_hi**2 - bar_lo**2) / h[d]
                e_hi = bar_hi * (np.roll(ud, -1, d) - ud) / h[d]
                adv += 0.5 * (e_hi + np.roll(e_hi, 1, d))
            else:
                bar_d_uk = 0.5 * (np.roll(uk, 1, d) + uk)  # node i along d, node J along k (J = i)
                bar_k_ud = 0.5 * (np.roll(ud, 1, k) + ud)
                flux = bar_d_uk * bar_k_ud
                div += (np.roll(flux, -1, k) - flux) / h[k]
                e = bar_d_uk * (ud - np.roll(ud, 1, k)) / h[k]
                adv += 0.5 * (e + np.roll(e, -1, k))
        out.append({"divergence": div, "advective": adv, "skew": 0.5 * (div + adv)}[form])
    return out


@pytest.mark.parametrize("form", FORMS)
def test_shear_hand_value(form):
    """Hand value: for u = (U, sin(2 pi x)) every form gives C_0 = 0 and C_1 = U cos(2 pi x) sin(2 pi h) / h."""
    g = _grid((16, 8), (True, True))
    big_u = 0.7
    x1 = g.coordinates("face1")[..., 0]
    u = (jnp.full(g.measure("face0").shape, big_u), jnp.sin(2 * jnp.pi * x1))
    c = mac_convection(_pad(g, u), g, form)
    h = g.spacing[0]
    want = big_u * jnp.cos(2 * jnp.pi * x1) * math.sin(2 * math.pi * h) / h
    assert_roundoff(
        float(jnp.max(jnp.abs(c[0]))), scale=big_u * 2 / h, n_ops=8, dtype="float64", label=f"shear C0 {form}"
    )
    defect = float(jnp.max(jnp.abs(c[1] - want)))
    # summed-term scale: two products of size U max|v| = U, divided by h
    assert_roundoff(defect, scale=big_u * 2 / h, n_ops=8, dtype="float64", label=f"shear C1 {form}")


@pytest.mark.parametrize("form", FORMS)
def test_matches_roll_transcription(form):
    """Morinishi et al. (1998) forms: the padded-slice implementation equals an independent np.roll transcription."""
    g = _grid((12, 10), (True, True), upper=(1.0, 0.75))
    u = _random(g, 3)
    c = mac_convection(_pad(g, u), g, form)
    ref = _roll_reference(u, g, form)
    for d in range(2):
        assert_array_roundoff(c[d], ref[d], n_ops=16, dtype="float64", label=f"roll {form} d{d}")


@pytest.mark.parametrize("shape", [(16, 12), (8, 6, 4)], ids=["2d", "3d"])
def test_skew_energy_neutral_any_u(shape):
    """Skew-symmetric form is energy neutral on periodic grids for every u: <u, C_skew(u)>_W = 0 (Morinishi 1998)."""
    g = _grid(shape, (True,) * len(shape), upper=(1.0, 0.75, 0.5)[: len(shape)])
    u = _random(g, 1)
    c = mac_convection(_pad(g, u), g, "skew")
    n = sum(a.size for a in u)
    assert_roundoff(
        _inner(g, u, c), scale=_inner_abs(g, u, c), n_ops=n + 16, dtype="float64", label=f"skew energy {shape}"
    )


@pytest.mark.parametrize("form", ["divergence", "advective"])
def test_div_adv_energy_needs_solenoidal(form):
    """Divergence and advective forms conserve energy only for discretely divergence-free u (Morinishi 1998)."""
    g = _grid((16, 12), (True, True), upper=(1.0, 0.75))
    u = _solenoidal(g, 2)
    c = mac_convection(_pad(g, u), g, form)
    n = sum(a.size for a in u)
    assert_roundoff(_inner(g, u, c), scale=_inner_abs(g, u, c), n_ops=n + 16, dtype="float64", label=f"{form} energy")
    r = _random(g, 2)
    cr = mac_convection(_pad(g, r), g, form)
    assert abs(_inner(g, r, cr)) > 1.0e-3 * _inner_abs(g, r, cr)  # non-solenoidal: identity fails (control)


def test_div_equals_adv_for_solenoidal():
    """Morinishi (1998): divergence and advective forms coincide when the discrete continuity equation holds."""
    g = _grid((16, 12), (True, True), upper=(1.0, 0.75))
    u = _solenoidal(g, 4)
    up = _pad(g, u)
    a, b = mac_convection(up, g, "divergence"), mac_convection(up, g, "advective")
    scale = max(float(jnp.max(jnp.abs(x))) for x in u) ** 2 / min(g.spacing)
    for d in range(2):
        assert_roundoff(
            float(jnp.max(jnp.abs(a[d] - b[d]))), scale=8 * scale, n_ops=24, dtype="float64", label=f"div-adv d{d}"
        )


def test_divergence_form_conserves_momentum():
    """Conservation form: sum over faces of C_div(u)_d telescopes to zero on periodic grids for every u."""
    g = _grid((16, 12), (True, True), upper=(1.0, 0.75))
    u = _random(g, 5)
    c = mac_convection(_pad(g, u), g, "divergence")
    w = math.prod(g.spacing)
    for d in range(2):
        assert_roundoff(
            float(w * jnp.sum(c[d])),
            scale=float(w * jnp.sum(jnp.abs(c[d]))),
            n_ops=c[d].size + 8,
            dtype="float64",
            label=f"momentum d{d}",
        )


def test_viscous_summation_by_parts():
    """Summation by parts: <u, L u>_W = -mac_enstrophy(u) on periodic grids for every u (section 4.3)."""
    g = _grid((16, 12), (True, True), upper=(1.0, 0.75))
    u = _random(g, 6)
    up = _pad(g, u)
    lu = mac_viscous(up, g)
    ens = float(mac_enstrophy(up, g))
    n = sum(a.size for a in u)
    assert_roundoff(_inner(g, u, lu) + ens, scale=_inner_abs(g, u, lu) + ens, n_ops=n + 8, dtype="float64", label="sbp")


def test_viscous_hand_value():
    """Hand value: L sin(2 pi x) = -(2 - 2 cos(2 pi h)) / h^2 sin(2 pi x) (three-point Laplacian symbol)."""
    g = _grid((16, 8), (True, True))
    x0 = g.coordinates("face0")[..., 0]
    u = (jnp.sin(2 * jnp.pi * x0), jnp.zeros(g.measure("face1").shape))
    lu = mac_viscous(_pad(g, u), g)
    h = g.spacing[0]
    want = -(2 - 2 * math.cos(2 * math.pi * h)) / h**2 * jnp.sin(2 * jnp.pi * x0)
    # summed-term scale of the three-point stencil: (1 + 2 + 1) max|u| / h^2
    assert_roundoff(
        float(jnp.max(jnp.abs(lu[0] - want))), scale=4 / h**2, n_ops=8, dtype="float64", label="viscous hand"
    )
    assert float(jnp.max(jnp.abs(lu[1]))) == 0.0


def _tg(x):
    """Smooth divergence-free periodic velocity on [0, 1]^2 (shifted Taylor-Green)."""
    s, c = jnp.sin, jnp.cos
    tp = 2 * jnp.pi
    return jnp.stack([s(tp * x[0]) * c(tp * x[1]) + 0.5, -c(tp * x[0]) * s(tp * x[1]) + 0.25])


def _exact_convection(x):
    """(u . grad) u from forward-mode AD of the exact field (equal to div(u u) since div u = 0)."""
    jac = jax.jacfwd(_tg)(x)
    return jac @ _tg(x)


@pytest.mark.parametrize("form", FORMS)
def test_design_order_two(form):
    """Taylor expansion: every form approximates (u . grad) u at second order on smooth periodic data."""
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        g = _grid((n, n), (True, True))
        pts = [g.coordinates(("face0", "face1")[d]) for d in range(2)]
        u = tuple(jax.vmap(jax.vmap(_tg))(pts[d])[..., d] for d in range(2))
        c = mac_convection(_pad(g, u), g, form)
        ex = [jax.vmap(jax.vmap(_exact_convection))(pts[d])[..., d] for d in range(2)]
        hs.append(g.spacing[0])
        errs.append(max(float(jnp.max(jnp.abs(c[d] - ex[d]))) for d in range(2)))
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=20.0, label=f"convection order {form}", n_ops_hint=16
    )


def _couette():
    g = _grid((8, 6), (True, False))
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), NoSlip((1.0, 0.0)))), order=2)
    y = g.coordinates("face0")[..., 1]
    return g, bc, (y, jnp.zeros(g.measure("face1").shape))


@pytest.mark.parametrize("form", FORMS)
def test_couette_walls_exact(form):
    """Plane Couette flow u = (y, 0) between no-slip walls is a steady solution: C(u) = 0 and L u = 0 exactly."""
    g, bc, u = _couette()
    up = bc.pad_velocity(u, g, 0.0, None)
    c = mac_convection(up, g, form)
    lu = mac_viscous(up, g)
    scale = 2.0 / min(g.spacing)
    for d in range(2):
        assert c[d].shape == u[d].shape
        assert_roundoff(
            float(jnp.max(jnp.abs(c[d]))), scale=scale, n_ops=16, dtype="float64", label=f"couette C {form} d{d}"
        )
        assert_roundoff(
            float(jnp.max(jnp.abs(lu[d]))), scale=4 * scale**2, n_ops=8, dtype="float64", label=f"couette L d{d}"
        )


def test_wall_boundary_faces_zero():
    """Section 2.2: the boundary-face slabs of the wall-normal component carry data, so every tendency there is zero."""
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (NoSlip((0.0, 0.0)), NoSlip((0.0, 0.0)))), order=4)
    g = _grid((8, 6), (True, False), halo=2)
    up = bc.pad_velocity(_random(g, 7), g, 0.0, None)
    for out in (*[mac_convection(up, g, f) for f in FORMS], mac_viscous(up, g)):
        assert float(jnp.max(jnp.abs(out[1][:, 0]))) == 0.0
        assert float(jnp.max(jnp.abs(out[1][:, -1]))) == 0.0
        assert float(jnp.max(jnp.abs(out[1][:, 1:-1]))) > 0.0


def test_enstrophy_hand_value_walls():
    """Hand value: Couette u = y has delta u = 1 on every tangential interval (ghosts included): (ny + 1) nx hx hy."""
    g, bc, u = _couette()
    ens = float(mac_enstrophy(bc.pad_velocity(u, g, 0.0, None), g))
    want = (6 + 1) * 8 * math.prod(g.spacing)
    assert_roundoff(ens - want, scale=want, n_ops=64, dtype="float64", label="enstrophy couette")


def _form_op(form):
    def op(up, g):
        return mac_convection(up, g, form)

    return op


_OPS = {**{f: _form_op(f) for f in FORMS}, "viscous": mac_viscous, "enstrophy": mac_enstrophy}


@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_dtype_and_jit(name, dtype):
    """D4 checklist: jit equals eager and the input dtype is preserved (float32 stays float32)."""
    g = _grid((8, 6), (True, True))
    up = _pad(g, _random(g, 8, dtype))
    op = _OPS[name]
    eager = op(up, g)
    jitted = eqx.filter_jit(op)(up, g)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert a.dtype == dtype
        assert_array_roundoff(a, b, n_ops=32, dtype=np.dtype(dtype).name, label=f"jit {name} {np.dtype(dtype).name}")


@pytest.mark.parametrize("name", list(_OPS))
def test_vmap_batch(name):
    """D4 checklist: vmap over a batch of velocities equals the per-sample loop."""
    g = _grid((8, 6), (True, True))
    ups = [_pad(g, _random(g, 10 + i)) for i in range(3)]
    batch = jax.tree.map(lambda *a: jnp.stack(a), *ups)
    op = _OPS[name]
    out = jax.vmap(lambda up: op(up, g))(batch)
    for i, up in enumerate(ups):
        one = op(up, g)
        for a, b in zip(jax.tree.leaves(out), jax.tree.leaves(one), strict=True):
            assert a.shape[1:] == b.shape
            assert_array_roundoff(a[i], b, n_ops=32, dtype="float64", label=f"vmap {name}")


@pytest.mark.parametrize("name", list(_OPS))
def test_no_retrace(name):
    """D4 checklist: repeated calls with the same shapes compile once."""
    g = _grid((8, 6), (True, True))
    op = _OPS[name]

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(up):
        return op(up, g)

    for seed in range(3):
        jax.block_until_ready(run(_pad(g, _random(g, seed))))


@pytest.mark.parametrize("name", list(_OPS))
def test_check_grads(name):
    """D4 checklist: forward and reverse derivatives match finite differences (polynomial maps, order 2)."""
    g = _grid((6, 4), (True, True))
    up = _pad(g, _random(g, 9))
    op = _OPS[name]
    check_grads(lambda *a: op(tuple(jnp.asarray(x) for x in a), g), up, order=2, modes=("fwd", "rev"))


def _bad_halo():
    g = _grid((8, 6), (True, True), halo=0)
    return tuple(jnp.zeros(g.measure(("face0", "face1")[d]).shape) for d in range(2)), g


def _bad_count():
    g = _grid((8, 6), (True, True))
    return (jnp.zeros((10, 8)),), g


def _bad_shape():
    g = _grid((8, 6), (True, True))
    return (jnp.zeros((10, 8)), jnp.zeros((8, 6))), g


@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize(
    ("rule", "make", "match"),
    [("halo", _bad_halo, "halo"), ("ncomp", _bad_count, "components"), ("shape", _bad_shape, "shape")],
    ids=["halo", "ncomp", "shape"],
)
def test_invalid_config_raises(name, rule, make, match):
    """D4 checklist: halo 0, a wrong component count and an unpadded component raise ValueError."""
    up, g = make()
    with pytest.raises(ValueError, match=match):
        _OPS[name](up, g)

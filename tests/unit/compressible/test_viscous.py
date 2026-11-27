"""Unit tests of the compressible Navier-Stokes viscous and heat fluxes (contract docs/design/phase-04.md section 6).

Laws checked: Newtonian stress with Stokes' hypothesis ``tau = mu (grad v + grad v^T) - (2/3) mu (div v) I`` and
Fourier heat flux ``q = -k grad T``, ``k = mu cp/Pr`` (Schlichting and Gersten 2017 doi:10.1007/978-3-662-52919-5,
chapter 3); exactness of the face gradients on linear fields; second-order truncation of the discrete divergence.
No reference key is used.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.compressible.eos import IdealGas
from cfdlab.compressible.viscous import ViscousFlux
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA, R = 1.4, 1.0
EOS = IdealGas(GAMMA, R)
MU, PR = 0.1, 0.7
VF = ViscousFlux(eos=EOS, mu=MU, prandtl=PR)
KAPPA = MU * GAMMA * R / (GAMMA - 1.0) / PR  # k = mu cp/Pr = 0.5


def _ext(dx, g):
    """Return padded widths: ghost cells continue the width of the boundary cell (module convention)."""
    return np.concatenate([np.full(g, dx[0]), dx, np.full(g, dx[-1])])


def _centres(lower, dx, g):
    """Return padded cell centres (node midpoints) for widths dx starting at node ``lower``."""
    e = _ext(dx, g)
    nodes = lower - g * dx[0] + np.concatenate([[0.0], np.cumsum(e)])
    return 0.5 * (nodes[:-1] + nodes[1:]), lower + np.concatenate([[0.0], np.cumsum(dx)])


def _widths(n, length, stretched, seed):
    """Interior widths: uniform, or positive non-uniform widths of total ``length``."""
    if not stretched:
        return np.full(n, length / n)
    rng = np.random.default_rng(seed)
    w = 1.0 + 0.6 * rng.uniform(-0.5, 0.5, n)
    return length * w / np.sum(w)


def _linear_case(shape, stretched, g=1, seed=0):
    """Return a padded primitive field, linear v = a + B x and T = T0 + b . x, rho = 1 + 0.1 x_0.

    Returns (w, widths, B, b, x, centres, nodes), ``x`` the padded centre coordinates.
    """
    rng = np.random.default_rng(seed)
    d = len(shape)
    lowers = [0.3, -0.7, 0.1][:d]
    lengths = [1.0, 1.4, 0.8][:d]
    dxs = [_widths(n, ln, stretched, seed + k) for k, (n, ln) in enumerate(zip(shape, lengths, strict=True))]
    cn = [_centres(lo, dx, g) for lo, dx in zip(lowers, dxs, strict=True)]
    x = np.stack(np.meshgrid(*[c for c, _ in cn], indexing="ij"), axis=-1)
    a = rng.uniform(-1.0, 1.0, d)
    bmat = rng.uniform(-2.0, 2.0, (d, d))  # bmat[j, i] = d v_j / d x_i
    b = rng.uniform(-1.0, 1.0, d)
    v = a + x @ bmat.T
    temp = 2.0 + x @ b
    rho = 1.0 + 0.1 * x[..., 0]
    w = np.concatenate([rho[..., None], v, (rho * R * temp)[..., None]], axis=-1)
    return w, tuple(jnp.asarray(dx) for dx in dxs), bmat, b, x, [c for c, _ in cn], [nd for _, nd in cn]


def _expected_linear(w, bmat, b, axis, g, mu=MU, kappa=KAPPA):
    """Face flux with the exact gradients and the arithmetic face averages of the scheme (NumPy)."""
    d = bmat.shape[0]
    n = w.shape[axis] - 2 * g
    inner = tuple(slice(g, w.shape[k] - g) if k != axis else slice(None) for k in range(d))
    wi = w[inner]
    qa = np.take(wi, np.arange(g - 1, g + n), axis=axis)
    qb = np.take(wi, np.arange(g, g + n + 1), axis=axis)
    vf = 0.5 * (qa[..., 1:-1] + qb[..., 1:-1])
    grad = bmat.T  # grad[i, j] = d_i v_j
    tau = mu * (grad + grad.T) - (2.0 / 3.0) * mu * np.trace(grad) * np.eye(d)
    mom = np.broadcast_to(tau[axis], vf.shape)
    energy = vf @ tau[axis] + kappa * b[axis]
    zero = np.zeros((*vf.shape[:-1], 1))
    return np.concatenate([zero, mom, energy[..., None]], axis=-1), vf


def test_hand_values():
    """Conductivity k = mu cp/Pr = 0.1 x 3.5/0.7 = 0.5; nu_eff = max(4/3, gamma/Pr) mu/rho = 2 x 0.1/rho."""
    assert_roundoff(VF.conductivity() - 0.5, scale=0.5, n_ops=4, dtype="float64", label="k")
    nu = np.asarray(VF.diffusivity(jnp.array([0.5, 2.0])))
    assert_array_roundoff(nu, np.array([0.4, 0.1]), n_ops=4, dtype="float64", label="nu_eff gamma/Pr")
    vf2 = ViscousFlux(eos=EOS, mu=0.3, prandtl=2.0)  # gamma/Pr = 0.7 < 4/3
    assert_array_roundoff(vf2.diffusivity(jnp.array([1.0])), np.array([0.4]), n_ops=4, dtype="float64", label="4/3")


CASES = {
    "2d_uniform": ((6, 5), False),
    "2d_stretched": ((6, 5), True),
    "3d_uniform": ((4, 3, 5), False),
    "3d_stretched": ((4, 3, 5), True),
}


@pytest.mark.parametrize("case", list(CASES))
def test_linear_fields_exact(case):
    """Linear velocity and temperature: the discrete face gradients are exact, so tau and q are exact.

    Round-off scale of the gradients (contract section 6): ``S = max |grad q| (1 + max|x|/min h)``, ``n_ops = 10``;
    the flux multiplies them by ``mu (2 + 2 D/3)`` (momentum) and adds ``D max|v_f|`` times that plus ``k S``
    (energy), the summed term magnitudes.
    """
    shape, stretched = CASES[case]
    d = len(shape)
    w, widths, bmat, b, x, _, _ = _linear_case(shape, stretched)
    s = max(np.max(np.abs(bmat)), np.max(np.abs(b))) * (
        1.0 + np.max(np.abs(x)) / min(float(np.min(dx)) for dx in widths)
    )
    for axis in range(d):
        out = np.asarray(VF.face_flux(jnp.asarray(w), widths, axis, 1))
        expected, vf = _expected_linear(w, bmat, b, axis, 1)
        assert out.shape == expected.shape
        np.testing.assert_array_equal(out[..., 0], 0.0)
        s_mom = MU * (2.0 + 2.0 * d / 3.0) * s
        s_e = s_mom * d * float(np.max(np.abs(vf))) + KAPPA * s
        defect = float(np.max(np.abs(out[..., 1:-1] - expected[..., 1:-1])))
        assert_roundoff(defect, scale=s_mom, n_ops=10, dtype="float64", label=f"{case} axis {axis} tau")
        defect = float(np.max(np.abs(out[..., -1] - expected[..., -1])))
        assert_roundoff(defect, scale=s_e, n_ops=10, dtype="float64", label=f"{case} axis {axis} energy")


@pytest.mark.parametrize("d", [2, 3])
def test_uniform_state_zero_flux(d):
    """A uniform state has zero gradients: the viscous flux is zero bitwise."""
    shape = (5, 4, 3)[:d]
    w0 = [*np.array([1.2, 0.3, -0.4, 0.5])[: d + 1].tolist(), 0.9]
    w = jnp.broadcast_to(jnp.asarray(w0), (*(n + 2 for n in shape), d + 2))
    widths = tuple(jnp.full(n, 0.25) for n in shape)
    for axis in range(d):
        np.testing.assert_array_equal(np.asarray(VF.face_flux(w, widths, axis, 1)), 0.0)


@pytest.mark.parametrize("d", [2, 3])
def test_stress_symmetric_trace_free(d):
    """Divergence-free linear field: tau = mu (grad v + grad v^T), symmetric and trace free (Stokes' hypothesis)."""
    shape = (5, 4, 3)[:d]
    w, widths, bmat, _, x, _, _ = _linear_case(shape, True, seed=7)
    bmat = bmat - np.trace(bmat) / d * np.eye(d)  # div v = tr(B) = 0
    v = x @ bmat.T
    w = np.concatenate([w[..., :1], v, w[..., -1:]], axis=-1)
    rows = []
    for axis in range(d):
        out = np.asarray(VF.face_flux(jnp.asarray(w), widths, axis, 1))
        rows.append(out[(0,) * d][1:-1])
    tau = np.stack(rows)
    scale = (
        MU
        * 2.0
        * float(np.max(np.abs(bmat)))
        * (1.0 + float(np.max(np.abs(x))) / float(min(np.min(dx) for dx in widths)))
    )
    assert_roundoff(float(np.max(np.abs(tau - tau.T))), scale=scale, n_ops=10, dtype="float64", label=f"D={d} sym")
    assert_roundoff(float(np.trace(tau)), scale=d * scale, n_ops=10, dtype="float64", label=f"D={d} trace")
    expected = MU * (bmat + bmat.T)
    assert_roundoff(float(np.max(np.abs(tau - expected))), scale=scale, n_ops=10, dtype="float64", label="mu(B+B^T)")


def _smooth_padded(n, g=1):
    """Smooth periodic primitive field on the unit square, cell centres, padded by periodic wrap."""
    h = 1.0 / n
    c = (np.arange(-g, n + g) + 0.5) * h
    x, y = np.meshgrid(c, c, indexing="ij")
    tp = 2.0 * np.pi
    rho = 1.0 + 0.2 * np.sin(tp * x) * np.cos(tp * y)
    u = 0.5 + 0.3 * np.sin(tp * x) * np.cos(tp * y)
    v = -0.2 + 0.4 * np.cos(tp * (x + y))
    temp = 1.5 + 0.25 * np.sin(tp * (x - 2.0 * y))
    return np.stack([rho, u, v, rho * R * temp], axis=-1), h


def test_linear_in_mu():
    """The flux is linear in mu (k = mu cp/Pr scales with it): F(2 mu) = 2 F(mu); mu = 0 gives zeros bitwise."""
    w, h = _smooth_padded(8)
    widths = (jnp.full(8, h), jnp.full(8, h))
    vf2 = ViscousFlux(eos=EOS, mu=2.0 * MU, prandtl=PR)
    vf0 = ViscousFlux(eos=EOS, mu=0.0, prandtl=PR)
    for axis in (0, 1):
        f1 = np.asarray(VF.face_flux(jnp.asarray(w), widths, axis, 1))
        f2 = np.asarray(vf2.face_flux(jnp.asarray(w), widths, axis, 1))
        assert_array_roundoff(f2, 2.0 * f1, n_ops=10, dtype="float64", label=f"linear in mu axis {axis}")
        np.testing.assert_array_equal(np.asarray(vf0.face_flux(jnp.asarray(w), widths, axis, 1)), 0.0)


def _exact_divergence():
    """SymPy: div F_v of the smooth field of ``_smooth_padded`` (Navier-Stokes stress and Fourier heat flux)."""
    x, y = sp.symbols("x y", real=True)
    tp = 2 * sp.pi
    u = sp.Rational(1, 2) + sp.Rational(3, 10) * sp.sin(tp * x) * sp.cos(tp * y)
    v = -sp.Rational(1, 5) + sp.Rational(2, 5) * sp.cos(tp * (x + y))
    temp = sp.Rational(3, 2) + sp.Rational(1, 4) * sp.sin(tp * (x - 2 * y))
    mu, kappa = sp.Float(MU), sp.Float(KAPPA)
    vel, xs = (u, v), (x, y)
    div = sum(sp.diff(vel[i], xs[i]) for i in range(2))
    tau = [
        [mu * (sp.diff(vel[j], xs[i]) + sp.diff(vel[i], xs[j])) - (i == j) * 2 * mu * div / 3 for j in range(2)]
        for i in range(2)
    ]
    flux = [[tau[i][0], tau[i][1], tau[i][0] * u + tau[i][1] * v + kappa * sp.diff(temp, xs[i])] for i in range(2)]
    exprs = [sum(sp.diff(flux[i][c], xs[i]) for i in range(2)) for c in range(3)]
    return sp.lambdify((x, y), exprs, "numpy")


def _apply(vf, w, widths):
    return tuple(vf.face_flux(w, widths, axis, 1) for axis in range(len(widths)))


def test_divergence_second_order():
    """Truncation of the discrete divergence of F_v on a smooth periodic field is O(h^2) (16, 32, 64 cells).

    Expected order 2, ``reference_abs = max |div F_v|``, ``n_ops_hint = 1``; exact divergence from SymPy at the cell
    centres (the cell-average difference is also O(h^2)).
    """
    exact = _exact_divergence()
    hs, errs, ref = [], [], 0.0
    for n in (16, 32, 64):
        w, h = _smooth_padded(n)
        widths = (jnp.full(n, h), jnp.full(n, h))
        f0, f1 = (np.asarray(f) for f in eqx.filter_jit(_apply)(VF, jnp.asarray(w), widths))
        div = (f0[1:] - f0[:-1]) / h + (f1[:, 1:] - f1[:, :-1]) / h
        c = (np.arange(n) + 0.5) * h
        x, y = np.meshgrid(c, c, indexing="ij")
        ex = np.stack([np.broadcast_to(e, x.shape) for e in exact(x, y)], axis=-1)
        assert np.max(np.abs(div[..., 0])) == 0.0
        errs.append(float(np.max(np.abs(div[..., 1:] - ex))))
        hs.append(h)
        ref = max(ref, float(np.max(np.abs(ex))))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=ref, label="viscous divergence", n_ops_hint=1)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Dtype-generic: float32 stays float32; jit equals eager; vmap over a batch axis equals the per-state call."""
    dname = str(np.dtype(dtype))
    w, h = _smooth_padded(6)
    wj = jnp.asarray(w, dtype=dtype)
    widths = (jnp.full(6, h, dtype=dtype), jnp.full(6, h, dtype=dtype))
    eager = _apply(VF, wj, widths)
    jitted = eqx.filter_jit(_apply)(VF, wj, widths)
    for k, (a, b) in enumerate(zip(eager, jitted, strict=True)):
        assert a.dtype == dtype
        assert b.dtype == dtype
        assert a.shape == ((7, 6, 4) if k == 0 else (6, 7, 4))
        assert_array_roundoff(b, a, n_ops=40, dtype=dname, label=f"{dname} jit axis {k}")
    rho = wj[..., 0]
    assert VF.diffusivity(rho).dtype == dtype
    batch = jax.vmap(lambda q: VF.face_flux(q, widths, 0, 1))(jnp.stack([wj, 1.1 * wj]))
    assert batch.shape == (2, 7, 6, 4)
    assert_array_roundoff(batch[1], VF.face_flux(1.1 * wj, widths, 0, 1), n_ops=40, dtype=dname, label="vmap")


def test_no_retracing():
    """Static configuration: repeated calls with equal shapes trace once."""
    w, h = _smooth_padded(6)
    widths = (jnp.full(6, h), jnp.full(6, h))

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(q):
        return VF.face_flux(q, widths, 1, 1)

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.asarray(w) * (1.0 + 0.05 * k))


@pytest.mark.slow  # 21.8 s measured on the loaded machine
def test_check_grads():
    """Smooth in the padded primitive data and the widths: check_grads (fwd and rev, order 2)."""
    w, widths, _, _, _, _, _ = _linear_case((4, 3), True)
    w = w + 0.05 * np.sin(np.arange(w.size)).reshape(w.shape)
    j = jnp.asarray
    check_grads(lambda q: VF.face_flux(j(q), widths, 1, 1), (j(w),), order=2, modes=["fwd", "rev"])
    check_grads(lambda a, b: VF.face_flux(j(w), (j(a), j(b)), 0, 1), widths, order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("mu_negative", lambda: ViscousFlux(eos=EOS, mu=-0.1, prandtl=PR)),
        ("prandtl_zero", lambda: ViscousFlux(eos=EOS, mu=MU, prandtl=0.0)),
        ("prandtl_negative", lambda: ViscousFlux(eos=EOS, mu=MU, prandtl=-1.0)),
    ],
)
def test_invalid_config_raises(rule, build):
    """Section 2.3 rules: ViscousFlux mu < 0 or prandtl <= 0 raise ValueError."""
    with pytest.raises(ValueError, match=r"mu must be >= 0|prandtl must be > 0"):
        build()


def test_int_coerced():
    """Static float configuration: int input is coerced with float()."""
    vf = ViscousFlux(eos=EOS, mu=1, prandtl=1)
    assert isinstance(vf.mu, float)
    assert isinstance(vf.prandtl, float)

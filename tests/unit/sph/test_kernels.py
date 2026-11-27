"""cfdlab.sph.kernels: cubic-spline (M4) and Wendland C2 SPH kernels (criterion P09-C01).

Sections: SymPy-derived normalizations and Gauss-Legendre integration of W, compact support and support-edge
smoothness, symmetry and dw against jax.grad(w), lattice moments (Wendland zeroth-moment order, first moment at
round-off, 1D cubic partition of unity with a negative control), then the unit checklist (hand values, abstractness,
invalid config, int config, shape/dtype/jit/vmap, check_grads, retracing).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jax.test_util import check_grads

from cfdlab.sph.kernels import AbstractSPHKernel, CubicSpline, WendlandC2, lattice_moments
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
)

pytestmark = pytest.mark.unit

CASES = [("cubic", 1), ("cubic", 2), ("cubic", 3), ("wendland", 2), ("wendland", 3)]
IDS = [f"{k}-{d}d" for k, d in CASES]
H = 1.3  # smoothing length used where the value of h is immaterial (not 1, so h scaling is exercised)


def _kernel(name, d):
    return CubicSpline(ndim=d) if name == "cubic" else WendlandC2(ndim=d)


def _sym_branches(name):
    """Closed-form shape pieces (q, lower, upper) written independently of the module (contract section 3.3)."""
    q = sp.Symbol("q", nonnegative=True)
    if name == "cubic":
        pieces = [
            (1 - sp.Rational(3, 2) * q**2 + sp.Rational(3, 4) * q**3, 0, 1),
            ((2 - q) ** 3 / 4, 1, 2),
        ]
    else:
        pieces = [((1 - q / 2) ** 4 * (2 * q + 1), 0, 2)]
    return q, pieces


SURFACE = {1: 2.0, 2: 2.0 * math.pi, 3: 4.0 * math.pi}  # |S^{d-1}| (two points in 1D)


# --------------------------------------------------------------------------------------------
# normalization
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_normalization_derived(name, d):
    """Normalization int_{R^d} W = 1: sigma_d = 1 / (|S^{d-1}| int_0^2 w q^{d-1} dq) derived by SymPy.

    Expected closed forms: cubic 2/3, 10/(7 pi), 1/pi (d = 1, 2, 3; Monaghan 1992), Wendland C2 7/(4 pi), 21/(16 pi)
    (d = 2, 3; Wendland 1995, Dehnen and Aly 2012). Then the implemented W is integrated by 6-point Gauss-Legendre per
    branch in r, exact for polynomial integrands of degree <= 11 (here <= 7).
    """
    k = _kernel(name, d)
    q, pieces = _sym_branches(name)
    surf = {1: sp.Integer(2), 2: 2 * sp.pi, 3: 4 * sp.pi}[d]
    integral = surf * sum(sp.integrate(w * q ** (d - 1), (q, a, b)) for w, a, b in pieces)
    sigma_sym = float(1 / sp.nsimplify(integral))
    assert_roundoff(abs(k.sigma() - sigma_sym), scale=sigma_sym, n_ops=4, dtype="float64", label=f"{name}{d}_sigma")
    xg, wg = np.polynomial.legendre.leggauss(6)
    total, scale = 0.0, 0.0
    for _, a, b in pieces:
        lo, hi = a * H, b * H
        r = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo)
        wq = 0.5 * (hi - lo) * wg
        f = np.asarray(k.W(jnp.asarray(r), H)) * r ** (d - 1) * SURFACE[d]
        total += float(np.sum(wq * f))
        scale += float(np.sum(np.abs(wq * f)))
    assert_roundoff(total - 1.0, scale=scale, n_ops=12, dtype="float64", label=f"{name}{d}_integral")


# --------------------------------------------------------------------------------------------
# compact support and smoothness at the support edge
# --------------------------------------------------------------------------------------------


def _directions(d, n, seed=1):
    v = np.random.default_rng(seed).normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_compact_support(name, d):
    """Compact support q = r/h < 2: W and grad are exactly 0 on [2, 3], W > 0 on (0, 2).

    Support-edge smoothness derived from the closed forms with q = 2 - s: cubic w = s^3/4 (orders 3 and 2 for W and
    dW/dr), Wendland w = 5 (s/2)^4 + O(s^5) (orders 4 and 3).
    """
    k = _kernel(name, d)
    q_out = np.linspace(2.0, 3.0, 101)
    r_out = jnp.asarray(q_out * H)
    assert jnp.array_equal(k.W(r_out, H), jnp.zeros(101))
    x_out = jnp.asarray(q_out[:, None] * H * _directions(d, 101))
    assert jnp.array_equal(k.grad(x_out, H), jnp.zeros((101, d)))
    q_in = np.linspace(0.0, 2.0, 203)[1:-1]
    assert_positive(np.asarray(k.W(jnp.asarray(q_in * H), H)), scale=k.sigma() / H**d, label=f"{name}{d}_positive")
    s = np.array([0.2, 0.1, 0.05, 0.025])
    r_edge = jnp.asarray(2.0 - s)
    w_err = np.abs(np.asarray(k.W(r_edge, 1.0)))
    dw_err = np.abs(np.asarray(k.dWdr(r_edge, 1.0)))
    p_w, p_dw = (3.0, 2.0) if name == "cubic" else (4.0, 3.0)
    assert_convergence_order(s, w_err, expected=p_w, reference_abs=k.sigma(), label=f"{name}{d}_edge_W")
    assert_convergence_order(s, dw_err, expected=p_dw, reference_abs=k.sigma(), label=f"{name}{d}_edge_dWdr")


# --------------------------------------------------------------------------------------------
# symmetry and the analytic derivative
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_symmetry(name, d):
    """Kernel symmetry W(x) = W(-x) and antisymmetry grad(-x) = -grad(x) bitwise; grad(0) = 0; dw = d w / dq.

    Monaghan 1992: radial kernels give antisymmetric pair gradients, the basis of SPH momentum conservation.
    """
    k = _kernel(name, d)
    x = jnp.asarray(np.random.default_rng(0).uniform(-2.5 * H, 2.5 * H, size=(1000, d)))
    r_p = jnp.sqrt(jnp.sum(x * x, axis=-1))
    r_m = jnp.sqrt(jnp.sum((-x) * (-x), axis=-1))
    assert jnp.array_equal(k.W(r_p, H), k.W(r_m, H))
    assert jnp.array_equal(k.grad(-x, H), -k.grad(x, H))
    assert jnp.array_equal(k.grad(jnp.zeros((1, d)), H), jnp.zeros((1, d)))
    q = np.linspace(0.0, 2.0, 403)[1:-1]
    if name == "cubic":
        q = q[np.abs(q - 1.0) > 1e-3]
    qj = jnp.asarray(q)
    dw = np.asarray(k.dw(qj))
    auto = np.asarray(jax.vmap(jax.grad(k.w))(qj))
    # Round-off scale rule (section 2.2): summed magnitude of the product-rule terms jax.grad(w) adds, which cancel
    # near q = 0 for Wendland (2 t^3 (2q + 1) against 2 t^4, t = 1 - q/2); for the cubic polynomial they are the
    # monomial derivatives 3q and 9/4 q^2 (q < 1) and 3/4 (2 - q)^2.
    if name == "cubic":
        scale = np.where(q < 1.0, 3.0 * q + 2.25 * q * q, 0.75 * (2.0 - q) ** 2)
    else:
        t = 1.0 - 0.5 * q
        scale = 2.0 * t**3 * (2.0 * q + 1.0) + 2.0 * t**4
    i = int(np.argmax(np.abs(auto - dw) / scale))
    assert_roundoff(auto[i] - dw[i], scale=float(scale[i]), n_ops=8, dtype="float64", label=f"{name}{d}_dw")


# --------------------------------------------------------------------------------------------
# lattice moments
# --------------------------------------------------------------------------------------------


@pytest.mark.slow  # measured 13.7 s to 19.6 s per case on the shared laptop
@pytest.mark.parametrize("d", [2, 3])
def test_lattice_zeroth_moment_order(d):
    """Lattice consistency of Wendland C2: |sum_j dx^d W(x_j) - 1| = O((dx/h)^(d+3)).

    Poisson summation: the lattice sum minus 1 is the sum of the kernel's Fourier transform at the nonzero dual
    lattice points 2 pi h k / dx, and the Wendland function psi_{d,1} has a transform decaying like |w|^-(d+3)
    (Wendland 1998, Theorem 2.1).
    """
    k = WendlandC2(ndim=d)
    kappas = [2.0, 2.5, 3.0, 4.0, 5.0]
    errs, n_points = [], 0
    for kappa in kappas:
        m = lattice_moments(k, 1.0 / kappa, 1.0, jnp.zeros(d))
        errs.append(abs(float(m["m0"]) - 1.0))
        n_points = int(m["n_support"])
    hs = [1.0 / kappa for kappa in kappas]
    assert_convergence_order(
        hs, errs, expected=d + 3.0, reference_abs=1.0, n_ops_hint=n_points, label=f"wendland{d}_lattice_m0"
    )


@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_lattice_first_moment(name, d):
    """First moment sum_j dx^d x_j W(x_j) = 0 on a lattice centred on the particle (kernel symmetry, Monaghan 2005)."""
    k = _kernel(name, d)
    m = lattice_moments(k, 0.4, 1.0, jnp.zeros(d))
    assert m["m1"].shape == (d,)
    defect = float(jnp.max(jnp.abs(m["m1"])))
    assert_roundoff(
        defect, scale=float(m["m1_scale"]), n_ops=int(m["n_support"]), dtype="float64", label=f"{name}{d}_m1"
    )


@pytest.mark.parametrize("offset", [0.0, 0.37], ids=["off0", "off037"])
@pytest.mark.parametrize("kappa", [1, 2, 3, 4])
def test_cubic_partition_of_unity_1d(kappa, offset):
    """Partition of unity of the 1D cubic spline on lattices with integer h/dx.

    The 1D cubic spline is the cubic B-spline of knot spacing h (Monaghan 1992), so for integer h/dx the lattice sum
    is exactly 1 at every offset: each of the h/dx cosets of shifts is a B-spline partition of unity.
    """
    dx = 1.0 / kappa
    m = lattice_moments(CubicSpline(ndim=1), dx, 1.0, jnp.asarray([offset * dx]))
    n = int(m["n_support"])
    assert_roundoff(float(m["m0"]) - 1.0, scale=1.0, n_ops=n, dtype="float64", label=f"cubic1_pou_{kappa}_{offset}")


@pytest.mark.parametrize("offset", [0.0, 0.37], ids=["off0", "off037"])
def test_cubic_partition_of_unity_negative_control(offset):
    """Negative control: at non-integer h/dx = 1.5 the 1D cubic lattice sum is not 1 (measured 4.1e-3, 2.7e-3)."""
    dx = 1.0 / 1.5
    m = lattice_moments(CubicSpline(ndim=1), dx, 1.0, jnp.asarray([offset * dx]))
    with pytest.raises(ToleranceError):
        assert_roundoff(
            float(m["m0"]) - 1.0, scale=1.0, n_ops=int(m["n_support"]), dtype="float64", label="cubic1_pou_neg"
        )


@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_lattice_moments_direct_sum(name, d):
    """Lattice moment definitions (Monaghan 2005): lattice_moments equals the direct NumPy sums.

    Over the (2 ceil(2h/dx) + 1)^d lattice: m0, m1 and the gradient matrix mg = sum dx^d x_j (x) grad_0 W(0 - x_j)
    (positive diagonal), with summed-magnitude scales.
    """
    k = _kernel(name, d)
    dx, h = 0.45, 1.1
    off = np.full(d, 0.13)
    m = lattice_moments(k, dx, h, jnp.asarray(off))
    kmax = math.ceil(2 * h / dx)
    idx = np.stack(np.meshgrid(*[np.arange(-kmax, kmax + 1)] * d, indexing="ij"), axis=-1).reshape(-1, d)
    x = off + dx * idx
    r = np.linalg.norm(x, axis=1)
    w = np.asarray(k.W(jnp.asarray(r), h))
    g = np.asarray(k.grad(jnp.asarray(-x), h))
    vol = dx**d
    n = idx.shape[0]
    assert m["mg"].shape == (d, d)
    assert int(m["n_support"]) == int(np.sum(r < 2 * h))
    assert_roundoff(float(m["m0"]) - vol * np.sum(w), scale=vol * np.sum(w), n_ops=n, dtype="float64", label="m0")
    assert_roundoff(float(m["m0_scale"]) - vol * np.sum(w), scale=vol * np.sum(w), n_ops=n, dtype="float64", label="s0")
    m1 = vol * np.sum(x * w[:, None], axis=0)
    s1 = vol * np.sum(r * w)
    assert_roundoff(float(np.max(np.abs(np.asarray(m["m1"]) - m1))), scale=s1, n_ops=n, dtype="float64", label="m1")
    assert_roundoff(float(m["m1_scale"]) - s1, scale=s1, n_ops=n, dtype="float64", label="s1")
    mg = vol * np.einsum("ja,jb->ab", x, g)
    sg = vol * np.sum(r * np.linalg.norm(g, axis=1))
    assert_roundoff(float(np.max(np.abs(np.asarray(m["mg"]) - mg))), scale=sg, n_ops=n, dtype="float64", label="mg")
    assert_roundoff(float(m["mg_scale"]) - sg, scale=sg, n_ops=n, dtype="float64", label="sg")
    assert_positive(np.diag(mg), scale=1.0, label=f"{name}{d}_mg_diag")


# --------------------------------------------------------------------------------------------
# unit checklist: hand values, abstractness, config, shape/dtype/jit/vmap, AD, retracing
# --------------------------------------------------------------------------------------------


def test_hand_values():
    """Hand values of the closed forms (Monaghan 1992, Dehnen and Aly 2012).

    Cubic w(0) = 1, w(1) = 1/4, w(1.5) = 1/32, dw(1) = -3/4; Wendland w(0) = 1, w(1) = 3/16, dw(1) = -5/8
    (dw = -5 q (1 - q/2)^3); W(0, h) = sigma / h^d.
    """
    q = jnp.asarray([0.0, 1.0, 1.5, 2.0])
    c, w = CubicSpline(ndim=2), WendlandC2(ndim=3)
    assert_array_roundoff(c.w(q), np.array([1.0, 0.25, 1.0 / 32.0, 0.0]), n_ops=6, dtype="float64", label="cubic_w")
    assert_array_roundoff(c.dw(q), np.array([0.0, -0.75, -3.0 / 16.0, 0.0]), n_ops=6, dtype="float64", label="cubic_dw")
    wq = np.array([1.0, 3.0 / 16.0, 1.0 / 64.0, 0.0])  # (1/4)^4 (2 q + 1) = 4 / 256 at q = 1.5
    assert_array_roundoff(w.w(q), wq, n_ops=8, dtype="float64", label="wendland_w")
    assert_array_roundoff(w.dw(q), np.array([0.0, -0.625, -7.5 / 64.0, 0.0]), n_ops=8, dtype="float64", label="w_dw")
    for k in (c, w):
        val = float(k.W(jnp.asarray(0.0), H))
        assert_roundoff(val - k.sigma() / H**k.ndim, scale=val, n_ops=4, dtype="float64", label="W0")
    g = WendlandC2(ndim=2).grad(jnp.asarray([[1.3, 0.0]]), 1.3)  # q = 1: dW/dr = sigma dw(1) / h^3 along +x
    ref = 7.0 / (4.0 * math.pi) * -0.625 / 1.3**3
    assert_array_roundoff(g, np.array([[ref, 0.0]]), n_ops=8, dtype="float64", label="wendland_grad_hand")
    assert CubicSpline.support == 2.0
    assert WendlandC2.support == 2.0


def test_abstract_kernel_not_instantiable():
    """AbstractSPHKernel declares w, dw and sigma abstract (ndim AbstractVar, support AbstractClassVar)."""
    with pytest.raises(TypeError):
        AbstractSPHKernel()  # pyright: ignore[reportAbstractUsage, reportCallIssue]  # why: abstract, must not build


@pytest.mark.parametrize(
    ("rule", "make"),
    [
        ("cubic_ndim", lambda n: CubicSpline(ndim=n)),
        ("wendland_ndim", lambda n: WendlandC2(ndim=n)),
    ],
    ids=["cubic_ndim", "wendland_ndim"],
)
def test_invalid_config_raises(rule, make):
    """Section 2.2 ValueError rules: ndim outside 1..3 (cubic) or 2..3 (Wendland C2 is not the 1D Wendland function)."""
    bad = [0, 4] if rule == "cubic_ndim" else [0, 1, 4]
    for n in bad:
        with pytest.raises(ValueError, match="ndim"):
            make(n)


def test_int_config_accepted():
    """Integer configuration is accepted: ndim as int and an integer smoothing length h in W, dWdr and grad."""
    k = WendlandC2(ndim=2)
    assert k.ndim == 2
    r = jnp.asarray([0.5, 1.5])
    assert_array_roundoff(k.W(r, 1), k.W(r, 1.0), n_ops=4, dtype="float64", label="int_h_W")
    assert_array_roundoff(k.dWdr(r, 1), k.dWdr(r, 1.0), n_ops=4, dtype="float64", label="int_h_dWdr")
    x = jnp.asarray([[0.3, -0.4]])
    assert_array_roundoff(k.grad(x, 2), k.grad(x, 2.0), n_ops=4, dtype="float64", label="int_h_grad")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_shape_dtype_jit_vmap(name, d, dtype):
    """W, dWdr and grad keep shape and dtype (float32 stays float32); jit, vmap and eager agree; moments keep dtype."""
    k = _kernel(name, d)
    tag = str(np.dtype(dtype))
    rng = np.random.default_rng(3)
    r = jnp.asarray(rng.uniform(0.0, 2.5 * H, (3, 4)), dtype=dtype)
    x = jnp.asarray(rng.uniform(-2.0 * H, 2.0 * H, (3, 4, d)), dtype=dtype)
    for fn, arg, shape in ((k.W, r, (3, 4)), (k.dWdr, r, (3, 4)), (k.grad, x, (3, 4, d))):
        eager = fn(arg, H)
        jitted = jax.jit(fn)(arg, H)
        vm = jax.vmap(lambda a, fn=fn: fn(a, H))(arg)
        assert eager.shape == shape
        assert eager.dtype == dtype
        assert jitted.dtype == dtype
        assert vm.dtype == dtype
        assert_array_roundoff(jitted, eager, n_ops=16, dtype=tag, label=f"{name}{d}_jit_{tag}")
        assert_array_roundoff(vm, eager, n_ops=16, dtype=tag, label=f"{name}{d}_vmap_{tag}")
    m = lattice_moments(k, 0.5, 1.0, jnp.zeros(d, dtype=dtype))
    for key in ("m0", "m1", "mg", "m0_scale", "m1_scale", "mg_scale"):
        assert m[key].dtype == dtype
    assert m["m0"].shape == ()
    assert m["mg"].shape == (d, d)


@pytest.mark.parametrize(("name", "d"), CASES, ids=IDS)
def test_check_grads(name, d):
    """W, dWdr and grad are C^1 away from the breakpoints q in {1, 2}: fwd and rev derivatives pass check_grads."""
    k = _kernel(name, d)
    r = jnp.asarray([0.11, 0.47, 0.83, 1.17, 1.52, 1.88]) * H
    check_grads(lambda a: k.W(jnp.asarray(a), H), (r,), order=1, modes=("fwd", "rev"))
    check_grads(lambda a: k.dWdr(jnp.asarray(a), H), (r,), order=1, modes=("fwd", "rev"))
    check_grads(lambda hh: k.W(r, jnp.asarray(hh)), (jnp.asarray(H),), order=1, modes=("fwd", "rev"))
    dirs = jnp.asarray(_directions(d, 6, seed=5))
    x = dirs * r[:, None]
    check_grads(lambda a: k.grad(jnp.asarray(a), H), (x,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    k = WendlandC2(ndim=2)

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x):
        return k.grad(x, H)

    jr = jax.jit(run)
    jr(jnp.zeros((4, 2)))
    jr(jnp.ones((4, 2)))

"""cfdlab.ml.pinn: Cole-Hopf series, Burgers residual, PINN data and loss (Phase 12 section 3.10, step 8).

Measured runtime (heavily loaded laptop, step 8): fast part 175 s (16 cases, mostly compile); the 12 cases above
10 s are marked slow by measurement; decided at the idle re-time.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.special import ive

from cfdlab.ml.layers import MLP
from cfdlab.ml.pinn import (
    BurgersPINNData,
    burgers_cole_hopf,
    burgers_pinn_data,
    burgers_pinn_loss,
    burgers_residual,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

NU = 0.1 / math.pi  # the P12-C05 viscosity, a = 1 / (2 pi nu) = 5
N_TERMS = 60
SERIES_OPS = 4 * N_TERMS + 16  # per term: scale, exp, cos or sin, multiply-add; plus the quotient
MLP_OPS = 64


def _series_parts(x, t, nu, n_terms):
    """NumPy float64 terms of phi and its derivatives (section 3.10), each with its majorant (abs-term sum).

    Returns dict g[name] (value) and s[name] (sum of |terms|) for phi, phi_x, phi_xx, phi_xxx, phi_t, phi_xt.
    """
    a = 1.0 / (2.0 * math.pi * nu)
    n = np.arange(1, n_terms + 1)
    k = n * math.pi
    c = 2.0 * (-1.0) ** n * ive(n, a)
    e = np.exp(-nu * np.outer(np.ravel(t), k**2))
    kx = np.outer(np.ravel(x), k)
    cos, sin = np.cos(kx), np.sin(kx)
    ce = c * e
    g = {
        "phi": ive(0, a) + np.sum(ce * cos, axis=1),
        "phi_x": -np.sum(ce * k * sin, axis=1),
        "phi_xx": -np.sum(ce * k**2 * cos, axis=1),
        "phi_xxx": np.sum(ce * k**3 * sin, axis=1),
    }
    g["phi_t"] = nu * g["phi_xx"]
    g["phi_xt"] = nu * g["phi_xxx"]
    ace = np.abs(ce)
    s = {
        "phi": ive(0, a) + np.sum(ace, axis=1),
        "phi_x": np.sum(ace * k, axis=1),
        "phi_xx": np.sum(ace * k**2, axis=1),
        "phi_xxx": np.sum(ace * k**3, axis=1),
    }
    s["phi_t"] = nu * s["phi_xx"]
    s["phi_xt"] = nu * s["phi_xxx"]
    return g, s


def _u_scale(x, t, nu, n_terms):
    """Max over points of 2 nu (S_1 / |phi| + |phi_x| S_0 / phi^2): first-order error of u per unit gamma."""
    g, s = _series_parts(x, t, nu, n_terms)
    return float(np.max(2 * nu * (s["phi_x"] / np.abs(g["phi"]) + np.abs(g["phi_x"]) * s["phi"] / g["phi"] ** 2)))


def _residual_from_phi(g, nu):
    """Cole-Hopf u = -2 nu phi_x / phi and r = u_t + u u_x - nu u_xx as an explicit function of phi's derivatives."""
    phi, px, pxx, pxxx, pt, pxt = (g[k] for k in ("phi", "phi_x", "phi_xx", "phi_xxx", "phi_t", "phi_xt"))
    u = -2 * nu * px / phi
    u_x = -2 * nu * (pxx / phi - px**2 / phi**2)
    u_t = -2 * nu * (pxt / phi - px * pt / phi**2)
    u_xx = -2 * nu * (pxxx / phi - 3 * px * pxx / phi**2 + 2 * px**3 / phi**3)
    return u_t + u * u_x - nu * u_xx


def _point_net(nu, n_terms):
    return lambda z: burgers_cole_hopf(z[0], z[1], nu, n_terms)


# ---------------------------------------------------------------- burgers_cole_hopf


def test_cole_hopf_initial_error():
    """Cole-Hopf at t = 0: phi_0 = exp(-a cos(pi x)) by the generating function of I_n, so u(x, 0) = -sin(pi x).

    Derived scale (first-order error of u = -2 nu phi_x / phi with |d phi| <= gamma S_0, |d phi_x| <= gamma S_1,
    S_j the sums of |terms|): 2 nu (S_1 / |phi| + |phi_x| S_0 / phi^2), maximized over the 256 points.
    """
    x = jnp.linspace(-1.0, 1.0, 256)
    u = jax.jit(lambda x: burgers_cole_hopf(x, jnp.zeros_like(x), NU, N_TERMS))(x)
    defect = np.abs(np.asarray(u) + np.sin(np.pi * np.asarray(x)))
    g, s = _series_parts(np.asarray(x), np.zeros(256), NU, N_TERMS)
    scale_i = 2 * NU * (s["phi_x"] / np.abs(g["phi"]) + np.abs(g["phi_x"]) * s["phi"] / g["phi"] ** 2)
    scale_i = scale_i + np.abs(np.sin(np.pi * np.asarray(x)))
    assert_roundoff(
        float(defect.max()), scale=float(scale_i.max()), n_ops=SERIES_OPS, dtype="float64", label="pinn.cole_hopf_t0"
    )


@pytest.mark.slow  # measured 11.9 s loaded (step 8)
def test_cole_hopf_pde_residual():
    """Cole-Hopf (Hopf 1950, Cole 1951): the Burgers residual of the series by jax.grad is round-off.

    Every truncation of the series solves phi_t = nu phi_xx term by term, so u = -2 nu phi_x / phi satisfies
    u_t + u u_x = nu u_xx exactly.

    Derived scale: first-order propagation sum_j |dR/dg_j| S_j of the absolute errors gamma S_j of the six phi
    derivatives g_j through the explicit residual R(g) (sensitivities by jax.grad, in the test), per point.
    """
    xs = np.linspace(-0.95, 0.95, 9)
    ts = np.asarray([0.0, 0.05, 0.2, 0.5, 1.0])
    xg, tg = (a.ravel() for a in np.meshgrid(xs, ts, indexing="ij"))
    net = _point_net(NU, N_TERMS)
    res = jax.jit(jax.vmap(lambda x, t: burgers_residual(net, x, t, NU)))(jnp.asarray(xg), jnp.asarray(tg))
    g, s = _series_parts(xg, tg, NU, N_TERMS)
    names = ("phi", "phi_x", "phi_xx", "phi_xxx", "phi_t", "phi_xt")

    def r_point(gv):
        return _residual_from_phi(dict(zip(names, gv, strict=True)), NU)

    gm = jnp.stack([jnp.asarray(g[k]) for k in names], axis=1)
    sens = np.abs(np.asarray(jax.jit(jax.vmap(jax.grad(r_point)))(gm)))
    scale_i = np.sum(sens * np.stack([s[k] for k in names], axis=1), axis=1)
    defect = np.abs(np.asarray(res))
    worst = int(np.argmax(defect / scale_i))
    assert_roundoff(
        float(defect[worst]), scale=float(scale_i[worst]), n_ops=SERIES_OPS, dtype="float64", label="pinn.residual"
    )
    assert_roundoff(
        float(defect.max()), scale=float(scale_i.max()), n_ops=SERIES_OPS, dtype="float64", label="pinn.residual_max"
    )


def test_cole_hopf_one_term_hand_case():
    """n_terms = 1: phi = I_0(a) - 2 I_1(a) e^{-nu pi^2 t} cos(pi x), u = -2 nu phi_x / phi (scaled Bessel ive)."""
    nu = 0.2
    a = 1.0 / (2.0 * math.pi * nu)
    x = np.asarray([-0.7, -0.2, 0.0, 0.3, 0.9])
    t = np.asarray([0.0, 0.1, 0.4, 0.25, 1.0])
    e = np.exp(-nu * math.pi**2 * t)
    phi = ive(0, a) - 2 * ive(1, a) * e * np.cos(math.pi * x)
    phi_x = 2 * ive(1, a) * e * math.pi * np.sin(math.pi * x)
    ref = -2 * nu * phi_x / phi
    u = burgers_cole_hopf(jnp.asarray(x), jnp.asarray(t), nu, 1)
    assert u.shape == (5,)
    assert_array_roundoff(u, ref, n_ops=32, dtype="float64", label="pinn.cole_hopf_hand")


def test_cole_hopf_odd_and_boundary():
    """u0 = -sin(pi x) is odd, so u(-x, t) = -u(x, t) and u(+-1, t) = 0 (sin(n pi) = 0) for all t."""
    x = jnp.asarray([0.1, 0.4, 0.8])
    t = jnp.asarray([0.3, 0.3, 0.7])
    assert_array_roundoff(
        burgers_cole_hopf(-x, t, NU, N_TERMS),
        -burgers_cole_hopf(x, t, NU, N_TERMS),
        n_ops=SERIES_OPS,
        dtype="float64",
        label="pinn.cole_hopf_odd",
    )
    tb = np.asarray([0.0, 0.5, 1.0, 0.0, 0.5, 1.0])
    xb = np.asarray([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    ub = np.abs(np.asarray(burgers_cole_hopf(jnp.asarray(xb), jnp.asarray(tb), NU, N_TERMS)))
    g, s = _series_parts(xb, tb, NU, N_TERMS)
    scale = 2 * NU * s["phi_x"] / np.abs(g["phi"])
    assert_roundoff(
        float(ub.max()), scale=float(scale.max()), n_ops=SERIES_OPS, dtype="float64", label="pinn.cole_hopf_boundary"
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_cole_hopf_dtype_jit_vmap(dtype):
    """Dtype contract on the batch shape *p (float32 stays float32), jit equals eager, vmap equals the loop."""
    x = jnp.linspace(-0.9, 0.9, 12, dtype=dtype).reshape(3, 4)
    t = jnp.linspace(0.0, 1.0, 12, dtype=dtype).reshape(3, 4)
    eager = burgers_cole_hopf(x, t, NU, 20)
    jitted = jax.jit(lambda x, t: burgers_cole_hopf(x, t, NU, 20))(x, t)
    assert eager.shape == (3, 4)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    amp = _u_scale(np.asarray(x, np.float64).ravel(), np.asarray(t, np.float64).ravel(), NU, 20)
    assert_roundoff(
        float(jnp.max(jnp.abs(jitted - eager))),
        scale=amp,
        n_ops=4 * 20 + 16,
        dtype=dtype,
        label=f"pinn.cole_hopf_jit.{dtype.__name__}",
    )
    rows = jax.vmap(lambda a, b: burgers_cole_hopf(a, b, NU, 20))(x, t)
    for i in range(3):
        assert_array_roundoff(
            rows[i], burgers_cole_hopf(x[i], t[i], NU, 20), n_ops=4 * 20 + 16, dtype=dtype, label="pinn.cole_hopf_vmap"
        )


@pytest.mark.slow  # measured 31.1 s loaded (step 8)
def test_cole_hopf_check_grads():
    """The series is smooth in (x, t): check_grads order 1, forward and reverse (float64; section 6 claim)."""
    x = jnp.asarray([-0.3, 0.2, 0.6])
    t = jnp.asarray([0.1, 0.4, 0.8])

    def f(x, t):
        # check_grads passes NumPy arrays; beartype requires jax arrays (section 2.1).
        return burgers_cole_hopf(jnp.asarray(x), jnp.asarray(t), NU, 10)

    check_grads(f, (x, t), order=1, modes=("fwd", "rev"))


def test_cole_hopf_no_retracing():
    """Repeated jitted calls with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x, t):
        return burgers_cole_hopf(x, t, NU, 8)

    y1 = run(jnp.asarray([0.1, 0.2]), jnp.asarray([0.3, 0.4]))
    y2 = run(jnp.asarray([-0.5, 0.6]), jnp.asarray([0.7, 0.1]))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- burgers_residual


def _poly_net(z):
    return z[0] ** 2 * z[1]


@pytest.mark.slow  # measured 11.1 s loaded (step 8)
def test_residual_hand_case():
    """Hand case u = x^2 t: u_t = x^2, u_x = 2 x t, u_xx = 2 t, so r = x^2 + 2 x^3 t^2 - 2 nu t."""
    nu = 0.3
    for x, t in [(0.5, 0.25), (-1.5, 2.0), (0.0, 1.0)]:
        r = burgers_residual(_poly_net, jnp.asarray(x), jnp.asarray(t), nu)
        ref = x**2 + 2 * x**3 * t**2 - 2 * nu * t
        assert r.shape == ()
        scale = x**2 + abs(2 * x**3 * t**2) + 2 * nu * abs(t)
        assert_roundoff(abs(float(r) - ref), scale=scale, n_ops=16, dtype="float64", label="pinn.residual_hand")


@pytest.mark.slow  # measured 47.8 s loaded (step 8)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_residual_dtype_jit_vmap(dtype):
    """float32 stays float32, jit equals eager, vmap over points equals the per-point loop (MLP network)."""
    mlp = MLP((2, 8, 1), "tanh", key=jax.random.key(0))
    net = lambda z: mlp(z)[0]  # noqa: E731
    xs = jnp.asarray([-0.4, 0.1, 0.7], dtype=dtype)
    ts = jnp.asarray([0.2, 0.5, 0.9], dtype=dtype)
    eager = burgers_residual(net, xs[0], ts[0], NU)
    jitted = jax.jit(lambda x, t: burgers_residual(net, x, t, NU))(xs[0], ts[0])
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert eager.shape == ()
    assert_array_roundoff(jitted, eager, n_ops=MLP_OPS, dtype=dtype, label=f"pinn.residual_jit.{dtype.__name__}")
    batch = jax.vmap(lambda x, t: burgers_residual(net, x, t, NU))(xs, ts)
    assert batch.shape == (3,)
    for i in range(3):
        assert_array_roundoff(
            batch[i], burgers_residual(net, xs[i], ts[i], NU), n_ops=MLP_OPS, dtype=dtype, label="pinn.residual_vmap"
        )


@pytest.mark.slow  # measured 54.4 s loaded (step 8)
def test_residual_check_grads():
    """The residual is smooth in (x, t) and in the network weights: check_grads order 1, fwd and rev (float64)."""
    mlp = MLP((2, 6, 1), "tanh", key=jax.random.key(1))

    def f(x, t, w0):
        m = eqx.tree_at(lambda m: m.weights[0], mlp, jnp.asarray(w0))
        return burgers_residual(lambda z: m(z)[0], jnp.asarray(x), jnp.asarray(t), NU)

    check_grads(f, (jnp.asarray(0.3), jnp.asarray(0.6), mlp.weights[0]), order=1, modes=("fwd", "rev"))


def test_residual_no_retracing():
    """Repeated jitted residual calls with the same shapes reuse one trace."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x, t):
        return burgers_residual(_poly_net, x, t, NU)

    r1 = run(jnp.asarray(0.5), jnp.asarray(0.25))
    r2 = run(jnp.asarray(-0.5), jnp.asarray(0.75))
    assert not bool(jnp.array_equal(r1, r2))


# ---------------------------------------------------------------- burgers_pinn_data


def test_pinn_data_recipe():
    """Collocation recipe of section 3.10: split(key, 3); xf ~ U(-1, 1), tf ~ U(0, 1), xi = linspace, tb ~ U(0, 1)."""
    key = jax.random.key(1)
    d = burgers_pinn_data(key, 50, 7, 9)
    assert isinstance(d, BurgersPINNData)
    k1, k2, k3 = jax.random.split(key, 3)
    np.testing.assert_array_equal(np.asarray(d.xf), np.asarray(jax.random.uniform(k1, (50,), minval=-1.0, maxval=1.0)))
    np.testing.assert_array_equal(np.asarray(d.tf), np.asarray(jax.random.uniform(k2, (50,))))
    np.testing.assert_array_equal(np.asarray(d.xi), np.asarray(jnp.linspace(-1.0, 1.0, 7)))
    np.testing.assert_array_equal(np.asarray(d.tb), np.asarray(jax.random.uniform(k3, (9,))))
    assert (d.xf.shape, d.tf.shape, d.xi.shape, d.tb.shape) == ((50,), (50,), (7,), (9,))
    assert d.xf.dtype == jnp.float64
    assert bool(jnp.all((d.xf >= -1) & (d.xf < 1)))
    assert bool(jnp.all((d.tf >= 0) & (d.tf < 1)))


@pytest.mark.slow  # measured 22.3 s loaded (step 8)
def test_pinn_data_jit_and_vmap_over_keys():
    """Determinism: jit equals eager (bitwise: same PRNG draws); vmap over keys equals the per-key loop; one trace."""
    keys = jax.random.split(jax.random.key(5), 3)

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(k):
        return burgers_pinn_data(k, 6, 4, 5)

    batch = jax.vmap(lambda k: burgers_pinn_data(k, 6, 4, 5))(keys)
    assert batch.xf.shape == (3, 6)
    for i in range(3):
        eager = burgers_pinn_data(keys[i], 6, 4, 5)
        jitted = run(keys[i])
        for a, b, c in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), jax.tree.leaves(batch), strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            np.testing.assert_array_equal(np.asarray(a), np.asarray(c[i]))


# ---------------------------------------------------------------- burgers_pinn_loss


def _zero_mlp(c):
    mlp = MLP((2, 4, 1), "tanh", key=jax.random.key(0))
    ws = tuple(jnp.zeros_like(w) for w in mlp.weights)
    bs = (jnp.zeros(4), jnp.asarray([c]))
    return eqx.tree_at(lambda m: (m.weights, m.biases), mlp, (ws, bs))


@pytest.mark.slow  # measured 23.3 s loaded (step 8)
def test_pinn_loss_constant_network_hand_case():
    """Hand case u = c (zero weights, output bias c): r = 0, so L = mean((c + sin(pi xi))^2) + c^2."""
    c = 0.3
    d = burgers_pinn_data(jax.random.key(2), 8, 7, 5)
    xi = np.linspace(-1.0, 1.0, 7)
    ref = np.mean((c + np.sin(np.pi * xi)) ** 2) + c**2
    loss = eqx.filter_jit(burgers_pinn_loss)(_zero_mlp(c), d, NU)  # eager is checked in test_pinn_loss_dtype_jit
    assert loss.shape == ()
    assert_roundoff(abs(float(loss) - ref), scale=float(ref), n_ops=32, dtype="float64", label="pinn.loss_hand")


@pytest.mark.slow  # measured 31.3 s loaded (step 8)
def test_pinn_loss_composition():
    """L = mean(r^2) + mean((u(xi, 0) + sin(pi xi))^2) + mean(concat(u(-1, tb), u(1, tb))^2) (section 3.10)."""
    mlp = MLP((2, 8, 8, 1), "tanh", key=jax.random.key(3))
    d = burgers_pinn_data(jax.random.key(4), 16, 5, 6)
    net = lambda z: mlp(z)[0]  # noqa: E731

    @jax.jit
    def reference(d):
        r = jax.vmap(lambda x, t: burgers_residual(net, x, t, NU))(d.xf, d.tf)
        ui = jnp.stack([net(jnp.stack([d.xi[i], jnp.asarray(0.0)])) for i in range(5)])
        ub = jnp.stack([net(jnp.stack([jnp.asarray(s), d.tb[i]])) for s in (-1.0, 1.0) for i in range(6)])
        return jnp.mean(r**2) + jnp.mean((ui + jnp.sin(jnp.pi * d.xi)) ** 2) + jnp.mean(ub**2)

    ref = float(reference(d))
    loss = eqx.filter_jit(burgers_pinn_loss)(mlp, d, NU)
    assert_roundoff(abs(float(loss) - ref), scale=ref, n_ops=MLP_OPS, dtype="float64", label="pinn.loss_terms")


@pytest.mark.slow  # measured 43.1 s loaded (step 8)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_pinn_loss_dtype_jit(dtype):
    """float32 data gives a float32 loss; filter_jit equals eager."""
    mlp = MLP((2, 6, 1), "tanh", key=jax.random.key(5))
    d0 = burgers_pinn_data(jax.random.key(6), 10, 4, 4)
    d = jax.tree.map(lambda a: a.astype(dtype), d0)
    eager = burgers_pinn_loss(mlp, d, NU)
    jitted = eqx.filter_jit(burgers_pinn_loss)(mlp, d, NU)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_roundoff(
        abs(float(jitted) - float(eager)),
        scale=float(eager),
        n_ops=MLP_OPS,
        dtype=dtype,
        label=f"pinn.loss_jit.{dtype.__name__}",
    )


@pytest.mark.slow  # measured 28.0 s loaded (step 8)
def test_pinn_loss_check_grads():
    """The loss is smooth in the network weights: check_grads order 1, forward and reverse (float64)."""
    mlp = MLP((2, 5, 1), "tanh", key=jax.random.key(7))
    d = burgers_pinn_data(jax.random.key(8), 6, 4, 4)

    @jax.jit
    def f(w0, b0):
        m = eqx.tree_at(lambda m: (m.weights[0], m.biases[0]), mlp, (jnp.asarray(w0), jnp.asarray(b0)))
        return burgers_pinn_loss(m, d, NU)

    check_grads(f, (mlp.weights[0], jnp.full((5,), 0.1)), order=1, modes=("fwd", "rev"))


def test_pinn_loss_no_retracing():
    """Repeated jitted loss calls with the same shapes reuse one trace."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, d):
        return burgers_pinn_loss(m, d, NU)

    d = burgers_pinn_data(jax.random.key(9), 6, 4, 4)
    l1 = run(MLP((2, 5, 1), "tanh", key=jax.random.key(10)), d)
    l2 = run(MLP((2, 5, 1), "tanh", key=jax.random.key(11)), d)
    assert float(l1) != float(l2)


# ---------------------------------------------------------------- invalid configuration

_X = jnp.asarray([0.1])
_INVALID = {
    "cole_hopf_nu_nonpositive": lambda: burgers_cole_hopf(_X, _X, 0.0, 4),
    "cole_hopf_n_terms_below_1": lambda: burgers_cole_hopf(_X, _X, NU, 0),
    "residual_nu_nonpositive": lambda: burgers_residual(_poly_net, jnp.asarray(0.1), jnp.asarray(0.1), -1.0),
    "data_n_f_below_1": lambda: burgers_pinn_data(jax.random.key(0), 0, 2, 2),
    "data_n_i_below_1": lambda: burgers_pinn_data(jax.random.key(0), 2, 0, 2),
    "data_n_b_below_1": lambda: burgers_pinn_data(jax.random.key(0), 2, 2, 0),
    "loss_nu_nonpositive": lambda: burgers_pinn_loss(_zero_mlp(0.0), burgers_pinn_data(jax.random.key(0), 2, 2, 2), 0),
}


@pytest.mark.parametrize("rule", sorted(_INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.10: nu > 0, n_terms >= 1, n_f, n_i, n_b >= 1 raise ValueError otherwise."""
    with pytest.raises(ValueError, match="must be"):
        _INVALID[rule]()

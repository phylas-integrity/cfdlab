"""Unit tests of the exact Euler Riemann solver (Toro 2009, chapter 4, doi:10.1007/b79761); registry-free.

No Toro table value appears here: every expected value is derived in the test (closed-form star states of
symmetric problems, Rankine-Hugoniot jumps, Riemann invariants, integral conservation). The validation against
Toro's tables is P03-C01 (tests/validation/euler1d), which reads the registry.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from cfdlab.fv.riemann.exact import (
    StarState,
    exact_cell_averages,
    exact_sample,
    exact_star_state,
    wave_speeds,
)
from cfdlab.testing import strategies as S
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

G = 1.4
N_ITER, RTOL = 20, 1e-15
Z = (G - 1.0) / (2.0 * G)


def _c(w):
    return float(np.sqrt(G * w[2] / w[0]))


def no_vacuum(lr):
    """Pressure positivity condition (Toro 2009, ch. 4): u_R - u_L < 2 (c_L + c_R)/(gamma - 1)."""
    left, right = lr
    return right[1] - left[1] < 2.0 * (_c(left) + _c(right)) / (G - 1.0)


PROBLEMS = S.riemann_problems(G).filter(no_vacuum)


def _f_k(p, w):
    """Toro's f_K(p) in NumPy with the summed magnitude of its terms (independent of the module)."""
    rho, _, pk = w
    ck = np.sqrt(G * pk / rho)
    if p > pk:
        a, b = 2.0 / ((G + 1.0) * rho), (G - 1.0) / (G + 1.0) * pk
        root = np.sqrt(a / (p + b))
        return (p - pk) * root, (p + pk) * root
    r = (p / pk) ** Z
    return 2.0 * ck / (G - 1.0) * (r - 1.0), 2.0 * ck / (G - 1.0) * (r + 1.0)


def _cons(w):
    w = np.asarray(w)
    return np.stack([w[..., 0], w[..., 0] * w[..., 1], w[..., 2] / (G - 1.0) + 0.5 * w[..., 0] * w[..., 1] ** 2], -1)


def _flux(w):
    w = np.asarray(w)
    rho, u, p = w[..., 0], w[..., 1], w[..., 2]
    e = p / (G - 1.0) + 0.5 * rho * u * u
    return np.stack([rho * u, rho * u * u + p, (e + p) * u], -1)


_star_jit = eqx.filter_jit(lambda a, b: exact_star_state(a, b, G, n_iter=N_ITER, rtol=RTOL))
_speeds_jit = eqx.filter_jit(lambda a, b: wave_speeds(a, b, G))
_sample_jit = eqx.filter_jit(lambda a, b, x: exact_sample(a, b, G, x))


def _star(left, right):
    """Jitted star state (one compile for every Hypothesis example of a test)."""
    return _star_jit(jnp.asarray(left), jnp.asarray(right))


def _speeds(left, right):
    return np.asarray(_speeds_jit(jnp.asarray(left), jnp.asarray(right)))


def _sample(left, right, xi):
    return np.asarray(_sample_jit(jnp.asarray(left), jnp.asarray(right), jnp.asarray(xi)))


def test_symmetric_two_rarefaction_closed_form():
    """Two symmetric rarefactions: p_* = [(c_L + c_R - (gamma - 1) du/2)/(c_L/p_L^z + c_R/p_R^z)]^(1/z), u_* = 0."""
    left, right = np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0, 1.0])
    c = _c(left)
    p_ref = ((2.0 * c - 0.5 * (G - 1.0) * 2.0) / (2.0 * c)) ** (1.0 / Z)
    st = _star(left, right)
    assert isinstance(st, StarState)
    assert_roundoff(float(st.p) - p_ref, scale=1.0, n_ops=60, dtype="float64", label="2R p_star")
    assert_roundoff(float(st.u), scale=2.0, n_ops=60, dtype="float64", label="2R u_star")
    rho_ref = (p_ref / 1.0) ** (1.0 / G)  # isentropic star density
    assert_roundoff(float(st.rho_l) - rho_ref, scale=1.0, n_ops=60, dtype="float64", label="2R rho_l")
    assert_roundoff(float(st.rho_r) - rho_ref, scale=1.0, n_ops=60, dtype="float64", label="2R rho_r")
    assert 1 <= int(st.iterations) <= 2  # the two-rarefaction guess is exact here


def test_symmetric_two_shock_closed_form():
    """Two symmetric shocks: f_K(p) = 1 gives A p^2 - (2A + 1) p + A - B = 0; u_* = 0; Rankine-Hugoniot density."""
    left, right = np.array([1.0, 1.0, 1.0]), np.array([1.0, -1.0, 1.0])
    a, b = 2.0 / (G + 1.0), (G - 1.0) / (G + 1.0)
    p_ref = ((2.0 * a + 1.0) + np.sqrt((2.0 * a + 1.0) ** 2 - 4.0 * a * (a - b))) / (2.0 * a)
    st = _star(left, right)
    assert_roundoff(float(st.p) - p_ref, scale=p_ref, n_ops=60, dtype="float64", label="2S p_star")
    assert_roundoff(float(st.u), scale=2.0, n_ops=60, dtype="float64", label="2S u_star")
    q = p_ref
    rho_ref = (q + b) / (b * q + 1.0)
    assert_roundoff(float(st.rho_l) - rho_ref, scale=rho_ref, n_ops=60, dtype="float64", label="2S rho_l")
    assert int(st.iterations) <= N_ITER


@given(lr=PROBLEMS)
def test_pressure_function_root(lr):
    """Toro (2009) ch. 4: f(p_*) = f_L(p_*) + f_R(p_*) + u_R - u_L = 0 at round-off.

    Scale: the summed magnitudes of the terms of f (inside f_K: ``2 c_K/(gamma - 1) ((p/p_K)^z + 1)`` on a
    rarefaction, ``(p + p_K) sqrt(A_K/(p + B_K))`` on a shock) plus ``|u_L| + |u_R|``; it bounds
    ``|f_L| + |f_R| + |u_R - u_L|``, the contract's scale, which vanishes for nearly equal states while the
    rounding of ``p_*`` does not.
    """
    left, right = lr
    st = _star(left, right)
    p = float(st.p)
    fl, sl = _f_k(p, left)
    fr, sr = _f_k(p, right)
    resid = fl + fr + right[1] - left[1]
    scale = sl + sr + abs(left[1]) + abs(right[1])
    assert_roundoff(resid, scale=scale, n_ops=60, dtype="float64", label="f(p_star)")
    u_ref = 0.5 * (left[1] + right[1]) + 0.5 * (fr - fl)
    assert_roundoff(float(st.u) - u_ref, scale=scale, n_ops=60, dtype="float64", label="u_star")
    assert 1 <= int(st.iterations) <= N_ITER
    assert p > 0.0


@given(lr=PROBLEMS)
def test_mirror_symmetry(lr):
    """Reflection x -> -x: swapping and reflecting the states keeps p_*, flips u_* and swaps the star densities."""
    left, right = lr
    a = _star(left, right)
    b = _star(right * np.array([1.0, -1.0, 1.0]), left * np.array([1.0, -1.0, 1.0]))
    _, sl = _f_k(float(a.p), left)
    _, sr = _f_k(float(a.p), right)
    scale = sl + sr + abs(left[1]) + abs(right[1])
    assert_roundoff(float(a.p - b.p), scale=float(a.p), n_ops=60, dtype="float64", label="mirror p")
    assert_roundoff(float(a.u + b.u), scale=scale, n_ops=60, dtype="float64", label="mirror u")
    rho_scale = max(left[0], right[0], float(a.rho_l), float(a.rho_r))
    assert_roundoff(float(a.rho_l - b.rho_r), scale=rho_scale, n_ops=60, dtype="float64", label="mirror rho_l")
    assert_roundoff(float(a.rho_r - b.rho_l), scale=rho_scale, n_ops=60, dtype="float64", label="mirror rho_r")


@given(lr=PROBLEMS)
def test_wave_speeds_ordered_and_sample_limits(lr):
    """Wave pattern: head_L <= tail_L < u_* < tail_R <= head_R; the sample is W_L left of all waves, W_R right."""
    left, right = lr
    s = _speeds(left, right)
    assert s.shape == (5,)
    assert np.all(np.diff(s) >= 0.0)
    w = _sample(left, right, np.array([s[0] - 1.0, s[4] + 1.0]))
    np.testing.assert_array_equal(w[0], left)
    np.testing.assert_array_equal(w[1], right)


def _rh_defect(speed, wa, wb):
    """Max over components of |S (U_b - U_a) - (F_b - F_a)| and the summed term magnitudes."""
    ua, ub, fa, fb = _cons(wa), _cons(wb), _flux(wa), _flux(wb)
    d = np.abs(speed * (ub - ua) - (fb - fa))
    sc = abs(speed) * (np.abs(ua) + np.abs(ub)) + np.abs(fa) + np.abs(fb)
    return float(np.max(d)), float(np.max(sc))


@given(lr=PROBLEMS)
def test_rankine_hugoniot_and_riemann_invariants(lr):
    """Toro (2009) ch. 3-4: Rankine-Hugoniot jumps across sampled shocks; u +- 2c/(gamma - 1) constant in fans."""
    left, right = lr
    st = _star(left, right)
    s = _speeds(left, right)
    u_star = float(st.u)
    sides = (
        (left, float(st.rho_l), s[0], s[1], 0.5 * (s[1] + u_star), +1.0),
        (right, float(st.rho_r), s[4], s[3], 0.5 * (s[3] + u_star), -1.0),
    )
    for w_k, rho_star, head, tail, inside_star, sign in sides:
        ws = _sample(left, right, np.array([inside_star]))[0]
        assert_roundoff(float(ws[2] - st.p), scale=float(st.p), n_ops=4, dtype="float64", label="star p sample")
        assert_roundoff(float(ws[0] - rho_star), scale=rho_star, n_ops=4, dtype="float64", label="star rho sample")
        if float(st.p) > w_k[2]:  # shock: head == tail == shock speed
            assert head == tail
            defect, scale = _rh_defect(head, w_k, ws)
            assert_roundoff(defect, scale=scale, n_ops=60, dtype="float64", label="rankine-hugoniot")
        else:  # rarefaction fan: generalised Riemann invariant through the fan
            fan = _sample(left, right, head + (tail - head) * np.array([0.1, 0.37, 0.5, 0.82, 0.95]))
            c = np.sqrt(G * fan[:, 2] / fan[:, 0])
            inv = fan[:, 1] + sign * 2.0 * c / (G - 1.0)
            ref = w_k[1] + sign * 2.0 * _c(w_k) / (G - 1.0)
            scale = float(np.max(np.abs(fan[:, 1]) + 2.0 * c / (G - 1.0))) + abs(ref)
            defect = float(np.max(np.abs(inv - ref)))
            assert_roundoff(defect, scale=scale, n_ops=60, dtype="float64", label="riemann invariant")
            ent = fan[:, 2] / fan[:, 0] ** G
            ent_ref = w_k[2] / w_k[0] ** G
            defect = float(np.max(np.abs(ent - ent_ref)))
            assert_roundoff(defect, scale=ent_ref, n_ops=60, dtype="float64", label="isentropic fan")


def test_cell_averages_of_constant_state():
    """A constant state is its own cell average: exact_cell_averages returns U(w) in every cell."""
    w = np.array([0.8, 0.3, 1.7])
    edges = jnp.linspace(0.0, 1.0, 11)
    avg = np.asarray(exact_cell_averages(jnp.asarray(w), jnp.asarray(w), G, edges, 0.2, 0.5, n_gauss=8))
    assert avg.shape == (10, 3)
    ref = np.broadcast_to(_cons(w), (10, 3))
    assert_array_roundoff(avg, ref, n_ops=60, dtype="float64", label="constant averages")


@pytest.mark.parametrize("n_gauss", [1, 3, 8])
def test_cell_averages_conserve_integral(n_gauss):
    """Integral conservation: h sum_i U_i = (x0 - a) U_L + (b - x0) U_R - t (F(U_R) - F(U_L)) while waves stay inside.

    Exact for every n_gauss on the piecewise-constant parts; the fans are integrated by Gauss-Legendre, so the
    identity is at round-off only for n_gauss = 8 (asserted); n_gauss = 1 and 3 are checked for shape only.
    """
    left, right = np.array([1.0, 0.0, 1.0]), np.array([0.25, 0.0, 0.2])
    t, x0, n = 0.15, 0.5, 40
    edges = jnp.linspace(0.0, 1.0, n + 1)
    avg = np.asarray(exact_cell_averages(jnp.asarray(left), jnp.asarray(right), G, edges, t, x0, n_gauss=n_gauss))
    assert avg.shape == (n, 3)
    assert np.all(np.isfinite(avg))
    s = np.asarray(wave_speeds(jnp.asarray(left), jnp.asarray(right), G))
    assert x0 + t * s[0] > 0.0
    assert x0 + t * s[4] < 1.0
    total = avg.sum(axis=0) / n
    ref = x0 * _cons(left) + (1.0 - x0) * _cons(right) - t * (_flux(right) - _flux(left))
    if n_gauss == 8:
        # A fan average with 8-point Gauss-Legendre: smooth integrand, error far below round-off scale here.
        scale = float(np.max(np.abs(_cons(left)) + np.abs(_cons(right))))
        defect = float(np.max(np.abs(total - ref)))
        assert_roundoff(defect, scale=scale, n_ops=6 * n_gauss * n, dtype="float64", label="integral conservation")


def test_vacuum_raises_eagerly_and_under_jit():
    """Toro (2009) ch. 4 pressure positivity condition: vacuum-generating data raise (ValueError; jit: runtime)."""
    left, right = jnp.array([1.0, -20.0, 1.0]), jnp.array([1.0, 20.0, 1.0])
    with pytest.raises(ValueError, match="vacuum"):
        exact_star_state(left, right, G, n_iter=N_ITER, rtol=RTOL)
    jitted = eqx.filter_jit(lambda a, b: exact_star_state(a, b, G, n_iter=N_ITER, rtol=RTOL).p)
    with pytest.raises(eqx.EquinoxRuntimeError, match="vacuum"):
        jax.block_until_ready(jitted(left, right))


@pytest.mark.parametrize(
    ("rule", "call"),
    [
        ("gamma", lambda: exact_star_state(jnp.ones(3), jnp.ones(3), 1.0, n_iter=N_ITER, rtol=RTOL)),
        ("gamma_sample", lambda: exact_sample(jnp.ones(3), jnp.ones(3), 0.9, jnp.zeros(2))),
        (
            "edges",
            lambda: exact_cell_averages(jnp.ones(3), jnp.ones(3), G, jnp.array([0.0, 0.5, 0.5]), 0.1, 0.0, n_gauss=2),
        ),
        ("t", lambda: exact_cell_averages(jnp.ones(3), jnp.ones(3), G, jnp.linspace(0, 1, 3), 0.0, 0.5, n_gauss=2)),
        (
            "n_gauss",
            lambda: exact_cell_averages(jnp.ones(3), jnp.ones(3), G, jnp.linspace(0, 1, 3), 0.1, 0.5, n_gauss=0),
        ),
    ],
)
def test_invalid_config_raises(rule, call):
    """Section 2.3: gamma <= 1, edges not strictly increasing, t <= 0, n_gauss < 1 raise ValueError."""
    with pytest.raises(ValueError, match=r"gamma|edges|t must|n_gauss"):
        call()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_jit_vmap(dtype):
    """Contract: dtype preserved, jit equals eager, vmap over a batch of problems equals the loop."""
    dname = str(np.dtype(dtype))
    left = jnp.array([1.0, 0.2, 1.0], dtype=dtype)
    right = jnp.array([0.3, -0.1, 0.25], dtype=dtype)
    xi = jnp.linspace(-2.0, 2.0, 9, dtype=dtype)
    edges = jnp.linspace(-1.0, 1.0, 9, dtype=dtype)

    def run(a, b):
        st = exact_star_state(a, b, G, n_iter=N_ITER, rtol=RTOL)
        return (
            st.p,
            st.u,
            exact_sample(a, b, G, xi),
            wave_speeds(a, b, G),
            exact_cell_averages(a, b, G, edges, 0.2, 0.0, n_gauss=4),
        )

    eager = run(left, right)
    jitted = eqx.filter_jit(run)(left, right)
    for e, j in zip(eager, jitted, strict=True):
        assert e.dtype == dtype
        assert j.dtype == dtype
        assert_array_roundoff(j, e, n_ops=200, dtype=dname, label="exact jit")
    assert eager[2].shape == (9, 3)
    assert eager[4].shape == (8, 3)
    assert exact_star_state(left, right, G, n_iter=N_ITER, rtol=RTOL).iterations.dtype in (jnp.int32, jnp.int64)
    batch_l = jnp.stack([left, right[::-1] * 0.0 + left])
    batch_r = jnp.stack([right, right * 1.5])
    vm = jax.vmap(lambda a, b: exact_star_state(a, b, G, n_iter=N_ITER, rtol=RTOL).p)(batch_l, batch_r)
    loop = jnp.stack(
        [exact_star_state(a, b, G, n_iter=N_ITER, rtol=RTOL).p for a, b in zip(batch_l, batch_r, strict=True)]
    )
    assert_array_roundoff(vm, loop, n_ops=200, dtype=dname, label="exact vmap")


def test_no_retracing():
    """Static n_iter, rtol, gamma: repeated calls with equal shapes trace once."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a, b):
        return exact_sample(a, b, G, jnp.linspace(-1.0, 1.0, 5))

    fj = jax.jit(f)
    for k in range(3):
        fj(jnp.array([1.0, 0.0, 1.0 + k]), jnp.array([0.5, 0.0, 0.5]))

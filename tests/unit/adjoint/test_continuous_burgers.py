"""cfdlab.adjoint.continuous_burgers: the characteristic adjoint of inviscid Burgers (Phase 11 section 3.4).

Sections: data of P11-C04, hand values, the change-of-variables identity at 4096 points (section 17 build-time
check), the shock time, validation, jit/vmap/dtype/retracing. AD of these closed forms is not claimed (section 6),
so there is no ``check_grads`` case; the identity test differentiates the change-of-variables quadrature, not the
module.

Derivation of the identity (rule 1). For ``T < T_s`` the map ``x0 -> X(x0) = x0 + u0(x0) T`` is a periodic
diffeomorphism and ``u(X(x0), T) = u0(x0)``, so with ``x = X(x0)``

    J(u0) = int w(x) u(x, T) dx = int w(x0 + u0 T) u0 (1 + u0' T) dx0.

Its first variation along a smooth periodic ``delta`` is

    dJ = int [w'(X) T delta u0 (1 + u0' T) + w(X) delta (1 + u0' T) + w(X) u0 delta' T] dx0
       = int w(X) delta dx0 + int d/dx0 [w(X) u0 delta T] dx0,

since ``d/dx0 [w(X) u0 delta T] = w'(X) (1 + u0' T) u0 delta T + w(X) u0' delta T + w(X) u0 delta' T``. The last
integral vanishes by periodicity, and ``lambda(x0, 0) = w(X(x0))``, so ``dJ = int lambda delta``. The n-point
periodic trapezoid sum of the exact derivative ``F'`` equals ``n h`` times the sum of the Fourier coefficients of
``F'`` at the nonzero multiples of ``n``, which for these entire trigonometric data is far below round-off at
``n = 4096`` (Trefethen and Weideman 2014, https://doi.org/10.1137/130932132), so the two quadratures agree at
round-off.
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.adjoint.continuous_burgers import (
    burgers_shock_time,
    characteristic_adjoint,
    characteristic_adjoint_cell_averages,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

_T = 0.2  # P11-C04 final time
_TWO_PI = 2.0 * np.pi


def _u0(x: Any) -> Any:
    """P11-C04 initial data (the Phase 03 Burgers smoke data)."""
    return 0.5 + 0.16 * jnp.sin(_TWO_PI * x + 0.3) + 0.04 * jnp.cos(3.0 * _TWO_PI * x + 1.1)


def _w(x: Any) -> Any:
    """P11-C04 weight of the linear functional ``J = int w u(., T)``."""
    return 1.0 + 0.5 * jnp.sin(_TWO_PI * x) + 0.2 * jnp.cos(2.0 * _TWO_PI * x + 0.4)


def _delta(x: Any) -> Any:
    """Variation direction of section 3.4."""
    return jnp.cos(_TWO_PI * x + 0.5)


def _ddx(f: Any, x: Any) -> Any:
    """Exact derivative of an elementwise function by forward AD (tangent of ones)."""
    return jax.jvp(f, (x,), (jnp.ones_like(x),))[1]


# ---------------------------------------------------------------- hand values


def test_hand_value_linear_data():
    """lambda(x0, 0) = w(x0 + u0(x0) T): u0(x) = x, w(x) = x^2, T = 1 give 4 x0^2, exact in binary."""
    x = jnp.asarray([1.0, 2.0, -0.5])
    lam = characteristic_adjoint(lambda s: s, lambda s: s**2, x, 1.0)
    np.testing.assert_array_equal(np.asarray(lam), np.asarray([4.0, 16.0, 1.0]))


def test_hand_value_zero_time_is_weight():
    """At T = 0 the adjoint is the terminal condition lambda(., T) = w (Giles and Pierce 2000)."""
    x = jnp.linspace(0.0, 1.0, 9)
    np.testing.assert_array_equal(np.asarray(characteristic_adjoint(_u0, _w, x, 0.0)), np.asarray(_w(x)))


def test_constant_state_is_translation():
    """For u0 = c the characteristics are parallel lines: lambda(x, 0) = w(x + c T) (Whitham 1974, section 2.8)."""
    x = jnp.linspace(0.0, 1.0, 17)
    lam = characteristic_adjoint(lambda s: 0.25 + 0.0 * s, _w, x, 0.4)
    assert_array_roundoff(lam, _w(x + 0.1), n_ops=20, dtype=np.float64, label="constant-state translation")


def test_cell_averages_hand_value():
    """u0 = 0, w = x^2 on [0, 1), n = 2: exact cell averages 1/12 and 7/12 (6-point Gauss is exact to degree 11)."""
    avg = characteristic_adjoint_cell_averages(
        lambda s: 0.0 * s, lambda s: s**2, n=2, lower=0.0, upper=1.0, t_final=0.3
    )
    assert avg.shape == (2,)
    assert_array_roundoff(avg, jnp.asarray([1.0 / 12.0, 7.0 / 12.0]), n_ops=40, dtype=np.float64, label="avg x^2")


def test_cell_averages_cubic_shifted_interval():
    """Gauss-Legendre with n_gauss = 2 integrates cubics exactly: average of x^3 over [a, b] = (b^4 - a^4) / (4 h)."""
    lower, upper, n = -1.0, 2.0, 3
    avg = characteristic_adjoint_cell_averages(
        lambda s: 0.0 * s, lambda s: s**3, n=n, lower=lower, upper=upper, t_final=0.0, n_gauss=2
    )
    edges = np.linspace(lower, upper, n + 1)
    exact = (edges[1:] ** 4 - edges[:-1] ** 4) / (4.0 * (edges[1:] - edges[:-1]))
    assert_array_roundoff(avg, jnp.asarray(exact), n_ops=40, dtype=np.float64, label="avg x^3")


def test_cell_averages_one_point_is_midpoint():
    """n_gauss = 1 is the midpoint rule: the cell average is lambda at the cell centre."""
    n = 8
    avg = characteristic_adjoint_cell_averages(_u0, _w, n=n, lower=0.0, upper=1.0, t_final=_T, n_gauss=1)
    centres = (jnp.arange(n) + 0.5) / n
    ref = characteristic_adjoint(_u0, _w, centres, _T)
    assert_array_roundoff(avg, ref, n_ops=40, dtype=np.float64, label="midpoint")


def test_cell_averages_sum_to_integral():
    """The sum h * (cell averages) is the Gauss quadrature of int lambda; it matches the 4096-point trapezoid sum."""
    n = 64
    avg = characteristic_adjoint_cell_averages(_u0, _w, n=n, lower=0.0, upper=1.0, t_final=_T)
    xq = jnp.arange(4096) / 4096.0
    lam_q = characteristic_adjoint(_u0, _w, xq, _T)
    total_gauss, total_trap = float(jnp.sum(avg)) / n, float(jnp.mean(lam_q))
    scale = float(jnp.mean(jnp.abs(lam_q)))
    assert_roundoff(total_gauss - total_trap, scale=scale, n_ops=4096 * 20, dtype=np.float64, label="int lambda")


# ---------------------------------------------------------------- change-of-variables identity (section 17 check)


def _cov_functional(eps: Any, xq: Any) -> Any:
    """Trapezoid sum of ``w(x0 + u T) u (1 + u' T)`` with ``u = u0 + eps delta`` (periodic, ``h = 1 / len(xq)``)."""
    u = _u0(xq) + eps * _delta(xq)
    du = _ddx(_u0, xq) + eps * _ddx(_delta, xq)
    return jnp.mean(_w(xq + u * _T) * u * (1.0 + du * _T))


def test_change_of_variables_identity_4096():
    """First variation of J(u0) = int w(x0 + u0 T) u0 (1 + u0' T) dx0 equals int lambda delta (module docstring).

    4096-point periodic trapezoid rule on both sides, P11-C04 data, T = 0.2 < T_s; scale sum_q |lambda_q delta_q| h
    and n_ops = 4096 * 20 (section 3.4). The defect is printed for the build-time record of section 17.
    """
    m = 4096
    xq = jnp.arange(m, dtype=jnp.float64) / m
    t_s = burgers_shock_time(_ddx(_u0, xq))
    assert_positive([t_s - _T], scale=t_s, label="T below shock time")
    _, dj = jax.jvp(lambda e: _cov_functional(e, xq), (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    terms = characteristic_adjoint(_u0, _w, xq, _T) * _delta(xq)
    rhs = jnp.mean(terms)
    scale = float(jnp.mean(jnp.abs(terms)))
    defect = float(dj - rhs)
    print(
        f"cov identity: dJ = {float(dj):.17e}, int lambda delta = {float(rhs):.17e}, defect = {defect:.3e}, "
        f"scale = {scale:.6e}"
    )
    assert_roundoff(defect, scale=scale, n_ops=m * 20, dtype=np.float64, label="change-of-variables identity")


def test_identity_negative_control_wrong_time():
    """Negative control: the adjoint built with T' = 0.21 instead of T = 0.2 breaks the identity far above round-off."""
    m = 4096
    xq = jnp.arange(m, dtype=jnp.float64) / m
    _, dj = jax.jvp(lambda e: _cov_functional(e, xq), (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    terms = characteristic_adjoint(_u0, _w, xq, 0.21) * _delta(xq)
    scale = float(jnp.mean(jnp.abs(terms)))
    with pytest.raises(AssertionError):
        assert_roundoff(float(dj - jnp.mean(terms)), scale=scale, n_ops=m * 20, dtype=np.float64, label="control")


# ---------------------------------------------------------------- shock time


def test_shock_time_hand_value():
    """T_s = 1 / max(-u0'): slopes (-2, 1, 0.5, -0.25) give 0.5, a returned Python float."""
    t_s = burgers_shock_time(jnp.asarray([-2.0, 1.0, 0.5, -0.25]))
    assert isinstance(t_s, float)
    assert t_s == 0.5


@pytest.mark.parametrize("slopes", [(0.0, 0.0), (0.0, 1.0, 3.0), (2.0,)])
def test_shock_time_nonnegative_slopes_is_inf(slopes: tuple[float, ...]):
    """Characteristics never cross when u0' >= 0 everywhere: T_s = inf."""
    assert burgers_shock_time(jnp.asarray(slopes)) == float("inf")


def test_shock_time_p11c04_data():
    """P11-C04 records T_s = 0.6212 for its data on 20001 points; the 1/3 margin of the C04 test holds."""
    x = jnp.linspace(0.0, 1.0, 20001)
    t_s = burgers_shock_time(_ddx(_u0, x))
    assert round(t_s, 4) == 0.6212
    assert_positive([t_s / 3.0 - _T], scale=t_s, label="C04 margin")


# ---------------------------------------------------------------- validation


_AVG_OK: dict[str, Any] = {"n": 4, "lower": 0.0, "upper": 1.0, "t_final": 0.1, "n_gauss": 3}


@pytest.mark.parametrize(
    ("rule", "field", "override"),
    [
        ("t_final_negative", "t_final", {"t_final": -0.1}),
        ("n_below_2", "n", {"n": 1}),
        ("upper_le_lower", "upper", {"upper": 0.0}),
        ("n_gauss_below_1", "n_gauss", {"n_gauss": 0}),
    ],
)
def test_invalid_config_raises(rule: str, field: str, override: dict[str, Any]):
    """Section 3.4 ValueError rules of the cell averages: t_final < 0, n < 2, upper <= lower, n_gauss < 1."""
    del rule
    with pytest.raises(ValueError, match=rf"^{field}\b"):
        characteristic_adjoint_cell_averages(_u0, _w, **{**_AVG_OK, **override})


def test_invalid_t_final_pointwise_raises():
    """characteristic_adjoint rejects t_final < 0 (the adjoint runs backward from T >= 0) naming ``t_final``."""
    with pytest.raises(ValueError, match="t_final"):
        characteristic_adjoint(_u0, _w, jnp.linspace(0.0, 1.0, 5), -1.0)


def test_int_config_accepted():
    """Integer t_final, lower and upper are coerced to float (section 2.1) and give the float results."""
    x = jnp.linspace(0.0, 1.0, 5)
    np.testing.assert_array_equal(
        np.asarray(characteristic_adjoint(_u0, _w, x, 1)), np.asarray(characteristic_adjoint(_u0, _w, x, 1.0))
    )
    a = characteristic_adjoint_cell_averages(_u0, _w, n=4, lower=0, upper=1, t_final=0)
    b = characteristic_adjoint_cell_averages(_u0, _w, n=4, lower=0.0, upper=1.0, t_final=0.0)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---------------------------------------------------------------- jit, vmap, dtype, retracing


def test_jit_equals_eager():
    """jax.jit of the pointwise adjoint (static T) equals the eager call (same XLA ops, elementwise)."""
    x = jnp.linspace(0.0, 1.0, 33)
    jitted = jax.jit(lambda s: characteristic_adjoint(_u0, _w, s, _T))
    assert_array_roundoff(jitted(x), characteristic_adjoint(_u0, _w, x, _T), n_ops=20, dtype=np.float64, label="jit")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_preserved(dtype: Any):
    """float32 points give a float32 adjoint and float64 points a float64 adjoint (Python-float T is weakly typed)."""
    x = jnp.linspace(0.0, 1.0, 9, dtype=dtype)
    lam = characteristic_adjoint(_u0, _w, x, _T)
    assert lam.dtype == dtype
    assert lam.shape == x.shape


def test_cell_averages_dtype_and_shape():
    """Cell averages have shape (n,) and the default float dtype (float64 under the test x64 setting)."""
    avg = characteristic_adjoint_cell_averages(_u0, _w, n=7, lower=0.0, upper=1.0, t_final=_T)
    assert avg.shape == (7,)
    assert avg.dtype == jnp.zeros(()).dtype


def test_vmap_batches():
    """Batching with vmap over a set of point sets equals the call on the stacked array (the map is elementwise)."""
    xs = jnp.linspace(0.0, 1.0, 24).reshape(3, 8)
    batched = jax.vmap(lambda s: characteristic_adjoint(_u0, _w, s, _T))(xs)
    assert batched.shape == (3, 8)
    assert_array_roundoff(batched, characteristic_adjoint(_u0, _w, xs, _T), n_ops=20, dtype=np.float64, label="vmap")


def test_no_retrace():
    """Repeated jitted calls with equal shapes and dtypes trace once (eqx.debug.assert_max_traces)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(s: Any) -> Any:
        return characteristic_adjoint(_u0, _w, s, _T)

    jf = jax.jit(f)
    for k in range(3):
        jf(jnp.linspace(0.0, 1.0 + k, 16)).block_until_ready()

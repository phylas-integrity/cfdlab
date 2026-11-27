"""cfdlab.adjoint.jacobian_spectrum: singular values of a Jacobian, dense and randomized (Phase 11 section 3.6).

Sections: hand values, the heat-propagator closed form, randomized against dense, validation, dtype and tracing.
AD of the spectrum is not claimed (section 6), so there is no ``check_grads`` case.

Closed form (rule 1, derived here). ``spectral.burgers1d`` with ``b = 0`` is ``s_t = L s`` with the diagonal
``L = -nu k^2`` on the 17 rfft coefficients of ``n = 32`` nodes. ETDRK4 (Cox and Matthews 2002,
https://doi.org/10.1006/jcph.2002.6995; contour coefficients of Kassam and Trefethen 2005,
https://doi.org/10.1137/S1064827502410633) advances by ``e^{L dt} s + (terms linear in N(.))``, and ``N = 0`` when
``b = 0``, so one step is ``s -> exp(-nu k^2 dt) s`` exactly up to the round-off of the contour mean. The model
evolves the coefficients as they are (the imaginary parts of modes 0 and 16 are not projected away), so on the
real view ``(Re s, Im s)`` of length 34 the map is diagonal with the entries ``exp(-nu k^2 dt)``, ``k = 0..16``,
each twice: these are its singular values.
"""

from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.adjoint.jacobian_spectrum import jacobian_singular_values
from cfdlab.adjoint.realview import flatten_real
from cfdlab.spectral.cases import make_burgers1d
from cfdlab.testing.tolerances import assert_array_roundoff
from cfdlab.time.exponential import ETDRK4

pytestmark = pytest.mark.unit

_NU = 0.05
_N = 32


def _heat_map(dt: float) -> tuple[Any, Any]:
    """One ETDRK4 step of the b = 0 Burgers model on the real view of its 17 coefficients: (map, x0)."""
    model = make_burgers1d(n=_N, nu=_NU, b=0.0)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    grid_x = np.arange(_N) * (2.0 * np.pi / _N)
    s0 = jnp.fft.rfft(jnp.asarray(np.sin(grid_x) + 0.5 + 0.3 * np.cos(3.0 * grid_x)))
    ss = stepper.init(model, s0, 0.0, dt, {})
    x0, unflatten = flatten_real(s0)

    def step(x: Any) -> Any:
        return flatten_real(stepper.step(model, unflatten(x), ss, 0.0, dt, {})[0])[0]

    return jax.jit(step), x0  # one compiled step per transformation instead of op-by-op dispatch


def _heat_closed_form(dt: float) -> np.ndarray:
    """exp(-nu k^2 dt), k = 0..16, each twice, sorted descending (module docstring)."""
    decay = np.exp(-_NU * np.arange(_N // 2 + 1) ** 2 * dt)
    return np.sort(np.concatenate([decay, decay]))[::-1]


def _linear(a: np.ndarray) -> Any:
    """Return the linear map x -> A x (its Jacobian is A everywhere)."""
    mat = jnp.asarray(a)
    return lambda x: mat @ x


# ---------------------------------------------------------------- hand values


def test_dense_hand_value_rectangular():
    """Singular values of A = [[3, 0, 0], [0, -4, 0]] are |eigenvalues of A A^T|^(1/2) = (4, 3), exact in binary."""
    sv = jacobian_singular_values(_linear(np.array([[3.0, 0.0, 0.0], [0.0, -4.0, 0.0]])), jnp.zeros(3))
    assert isinstance(sv, np.ndarray)
    assert sv.shape == (2,)
    assert sv.dtype == np.float64
    assert_array_roundoff(sv, np.array([4.0, 3.0]), n_ops=9, dtype=np.float64, label="diag 4 3")


def test_dense_nonlinear_map_at_point():
    """f(x) = x^2 has Jacobian diag(2 x): at x0 = (1, -2, 3) the singular values are (6, 4, 2)."""
    sv = jacobian_singular_values(lambda x: x**2, jnp.asarray([1.0, -2.0, 3.0]))
    assert_array_roundoff(sv, np.array([6.0, 4.0, 2.0]), n_ops=9, dtype=np.float64, label="x^2")


def test_dense_first_k():
    """With k = 2 the result is the two largest singular values of the Jacobian, in descending order."""
    sv = jacobian_singular_values(lambda x: x**2, jnp.asarray([1.0, -2.0, 3.0]), k=2)
    assert sv.shape == (2,)
    assert_array_roundoff(sv, np.array([6.0, 4.0]), n_ops=9, dtype=np.float64, label="first k")


def test_dense_rotation_has_unit_singular_values():
    """An orthogonal Jacobian (rotation by 0.7 rad) has all singular values 1 (U Sigma V^T with Sigma = I)."""
    c, s = np.cos(0.7), np.sin(0.7)
    sv = jacobian_singular_values(_linear(np.array([[c, -s], [s, c]])), jnp.zeros(2))
    assert_array_roundoff(sv, np.ones(2), n_ops=8, dtype=np.float64, label="rotation")


def test_randomized_exact_on_low_rank():
    """Halko et al. 2011 Theorem 1.1 bound is zero for rank(J) <= k: a rank-2 6 x 5 Jacobian is recovered exactly.

    A = U diag(5, 2) V^T with orthonormal U, V; k = 2, so the sketch spans range(A) and the singular values of
    B = Q^T A are those of A up to round-off (n_ops = 5 * 7 * 6: six passes of A or A^T over the l = 5 columns).
    """
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.standard_normal((6, 2)))
    v, _ = np.linalg.qr(rng.standard_normal((5, 2)))
    a = u @ np.diag([5.0, 2.0]) @ v.T
    sv = jacobian_singular_values(_linear(a), jnp.zeros(5), k=2, method="randomized", key=jax.random.key(0))
    assert sv.shape == (2,)
    assert_array_roundoff(sv, np.array([5.0, 2.0]), n_ops=5 * 7 * 6, dtype=np.float64, label="low rank")


# ---------------------------------------------------------------- heat propagator (section 3.6 closed form)


def test_heat_jacobian_is_diagonal():
    """The b = 0 ETDRK4 step is diagonal on the real view: off-diagonal entries 0, diagonal exp(-nu k^2 dt)."""
    step, x0 = _heat_map(2.0)
    jac = np.asarray(jax.jacfwd(step)(x0))
    assert jac.shape == (34, 34)
    np.testing.assert_array_equal(jac - np.diag(np.diag(jac)), np.zeros((34, 34)))
    decay = np.exp(-_NU * np.arange(_N // 2 + 1) ** 2 * 2.0)
    assert_array_roundoff(np.diag(jac), np.concatenate([decay, decay]), n_ops=34**2, dtype=np.float64, label="diag")


@pytest.mark.parametrize("dt", [0.1, 2.0])
def test_dense_heat_propagator(dt: float):
    """Dense singular values of one heat step equal exp(-nu k^2 dt), k = 0..16, each twice (module docstring)."""
    step, x0 = _heat_map(dt)
    sv = jacobian_singular_values(step, x0)
    assert sv.shape == (34,)
    ref = _heat_closed_form(dt)
    print(f"dense heat dt={dt}: max defect {np.max(np.abs(sv - ref)):.3e}, ref max {ref.max():.3e}")
    assert_array_roundoff(sv, ref, n_ops=34**2, dtype=np.float64, label=f"dense heat dt={dt}")


def test_randomized_matches_dense():
    """Randomized SVD (Halko et al. 2011, Algorithms 4.4 and 5.1) matches dense on the fast-decay heat step.

    dt = 2.0 (sigma_9 = 0.2019, sigma_19 = 3.04e-4), k = 8, oversample 10, power_iters 2, key(4);
    n_ops = 34 * 18 * 6 (six passes of J or J^T over 18 columns, section 3.6).
    """
    step, x0 = _heat_map(2.0)
    dense = jacobian_singular_values(step, x0)
    rand = jacobian_singular_values(step, x0, k=8, method="randomized", key=jax.random.key(4))
    assert rand.shape == (8,)
    print(f"randomized vs dense: max defect {np.max(np.abs(rand - dense[:8])):.3e}, ref max {dense[0]:.3e}")
    assert_array_roundoff(rand, dense[:8], n_ops=34 * 18 * 6, dtype=np.float64, label="randomized heat")


def test_randomized_no_power_iteration_is_worse():
    """Negative control: power_iters = 0 leaves the error above round-off (section 3.6 measured 6.7e-7)."""
    step, x0 = _heat_map(2.0)
    dense = jacobian_singular_values(step, x0)
    rand = jacobian_singular_values(step, x0, k=8, method="randomized", key=jax.random.key(4), power_iters=0)
    print(f"power_iters=0 defect {np.max(np.abs(rand - dense[:8])):.3e}")
    with pytest.raises(AssertionError):
        assert_array_roundoff(rand, dense[:8], n_ops=34 * 18 * 6, dtype=np.float64, label="control")


def test_randomized_full_k_default():
    """With k = None the randomized method sketches min(n, m) columns and returns every singular value."""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((4, 3))
    sv = jacobian_singular_values(_linear(a), jnp.zeros(3), method="randomized", key=jax.random.key(1))
    ref = np.linalg.svd(a, compute_uv=False)
    assert sv.shape == (3,)
    assert_array_roundoff(sv, ref, n_ops=4 * 3 * 6, dtype=np.float64, label="randomized full")


# ---------------------------------------------------------------- validation


_A23 = np.arange(6.0).reshape(2, 3)


@pytest.mark.parametrize(
    ("rule", "field", "kwargs"),
    [
        ("k_below_1", "k", {"k": 0}),
        ("k_above_min_dim", "k", {"k": 3}),
        ("oversample_negative", "oversample", {"oversample": -1}),
        ("power_iters_negative", "power_iters", {"power_iters": -1}),
        ("randomized_without_key", "key", {"method": "randomized"}),
    ],
)
def test_invalid_config_raises(rule: str, field: str, kwargs: dict[str, Any]):
    """Section 3.6 ValueError rules: k < 1, k > min(n, m), oversample < 0, power_iters < 0, randomized without key."""
    del rule
    with pytest.raises(ValueError, match=rf"^{field}\b"):
        jacobian_singular_values(_linear(_A23), jnp.zeros(3), **kwargs)


def test_int_config_accepted():
    """Integer k, oversample and power_iters are the declared types; the randomized result equals the dense one."""
    sv = jacobian_singular_values(
        _linear(_A23), jnp.zeros(3), k=2, method="randomized", key=jax.random.key(2), oversample=0, power_iters=1
    )
    ref = np.linalg.svd(_A23, compute_uv=False)
    assert_array_roundoff(sv, ref, n_ops=2 * 3 * 6, dtype=np.float64, label="int config")


# ---------------------------------------------------------------- dtype, jit, tracing


@pytest.mark.parametrize("method", ["dense", "randomized"])
def test_float32_input_gives_float64_values(method: Literal["dense", "randomized"]):
    """float32 maps are decomposed in float64 NumPy (section 2.1): the result is float64, accurate to float32."""
    a = np.array([[3.0, 0.0, 0.0], [0.0, -4.0, 0.0]], dtype=np.float32)
    sv = jacobian_singular_values(_linear(a), jnp.zeros(3, jnp.float32), method=method, key=jax.random.key(0))
    assert sv.dtype == np.float64
    assert_array_roundoff(sv, np.array([4.0, 3.0]), n_ops=2 * 3 * 6, dtype=np.float32, label=f"float32 {method}")


@pytest.mark.parametrize("method", ["dense", "randomized"])
def test_jit_map_equals_eager_map(method: Literal["dense", "randomized"]):
    """A jax.jit-compiled map gives the same spectrum as the eager map (same Jacobian, same NumPy SVD)."""
    a = jnp.asarray(np.random.default_rng(11).standard_normal((5, 4)))

    def step(x: Any) -> Any:
        return jnp.tanh(a @ x)

    x0 = jnp.linspace(-0.5, 0.5, 4)
    kw: dict[str, Any] = {"k": 3, "method": method, "key": jax.random.key(4)}
    eager = jacobian_singular_values(step, x0, **kw)
    jitted = jacobian_singular_values(jax.jit(step), x0, **kw)
    assert_array_roundoff(jitted, eager, n_ops=5 * 4 * 6, dtype=np.float64, label=f"jit {method}")


def test_vmapped_map_batches():
    """A vmap-batched map (block-diagonal Jacobian of two copies) has each singular value of one copy twice."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((3, 3))
    single = jacobian_singular_values(_linear(a), jnp.zeros(3))
    batched = jacobian_singular_values(lambda x: jax.vmap(_linear(a))(x.reshape(2, 3)).ravel(), jnp.zeros(6))
    assert_array_roundoff(batched, np.repeat(single, 2), n_ops=36, dtype=np.float64, label="vmap block")


def test_trace_count_bounded():
    """The map is traced twice by the dense path and power_iters + 3 times by the randomized path (one vjp closure).

    Both paths trace f once in jax.eval_shape (output length m for the k check); dense adds one jax.jacfwd trace,
    randomized one jvp sketch, one jvp per power iteration and one jax.vjp whose closure serves every J^T product.
    """
    a = jnp.asarray(_A23)

    for max_traces, kw in ((2, {}), (5, {"method": "randomized", "key": jax.random.key(0), "power_iters": 2})):

        @eqx.debug.assert_max_traces(max_traces=max_traces)
        def f(x: Any) -> Any:
            return a @ x

        jacobian_singular_values(f, jnp.zeros(3), **kw)

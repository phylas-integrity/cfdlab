"""cfdlab.ibm.kernels: Peskin 4-point and Roma 3-point delta kernels (criterion P05-C13, kernel part).

Sections: hand values and support, moment identities (Hypothesis offsets and a dense offset sweep), the Roma3
even/odd negative control, C1 regularity at the breakpoints, abstractness, shape/dtype/jit/vmap, AD, retracing.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from jax.test_util import check_grads

from cfdlab.ibm.kernels import AbstractDeltaKernel, Peskin4, Roma3, kernel_moments
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

KERNELS = {"peskin4": Peskin4(), "roma3": Roma3()}
SQUARE = {"peskin4": 3.0 / 8.0, "roma3": 1.0 / 2.0}  # derived in Peskin 2002 section 6 and Roma et al. 1999
# contract section 10 P05-C13: Roma3 even-shift sum deviates from 1/2 by more than this (measured 0.17)
ROMA_EVEN_DEVIATION_MIN = 0.1
OFFSET = st.floats(0.0, 1.0, exclude_max=True, allow_subnormal=False)
RNG = np.random.default_rng(20261119)


def _terms(kernel, r):
    """Shifted offsets z = r - j and weights phi(z) over j = -support..support (NumPy float64)."""
    j = np.arange(-kernel.support, kernel.support + 1)
    z = r - j
    return j, z, np.asarray(kernel.phi(jnp.asarray(z)))


# --------------------------------------------------------------------------------------------
# hand values
# --------------------------------------------------------------------------------------------


def test_peskin4_hand_values():
    """Peskin (2002) eq. 6.27: phi(0) = 1/2, phi(1/2) = (2 + sqrt 2)/8, phi(1) = 1/4, phi(3/2) = (2 - sqrt 2)/8."""
    r = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, -1.0])
    expect = np.array([0.5, (2 + np.sqrt(2)) / 8, 0.25, (2 - np.sqrt(2)) / 8, 0.0, 0.0, 0.25])
    assert_array_roundoff(Peskin4().phi(r), expect, n_ops=6, dtype="float64", label="peskin4_hand")
    assert Peskin4.support == 4


def test_roma3_hand_values():
    """Roma, Peskin and Berger (1999): phi(0) = 2/3, phi(1/2) = 1/2, phi(1) = 1/6, phi(3/2) = 0, zero outside."""
    r = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0, -0.5])
    expect = np.array([2.0 / 3.0, 0.5, 1.0 / 6.0, 0.0, 0.0, 0.5])
    assert_array_roundoff(Roma3().phi(r), expect, n_ops=6, dtype="float64", label="roma3_hand")
    assert Roma3.support == 3


@pytest.mark.parametrize("name", list(KERNELS))
def test_even_nonnegative_compact_support(name):
    """The kernel phi is even, nonnegative and vanishes for |r| >= support / 2 (definition of both kernels)."""
    k = KERNELS[name]
    r = jnp.asarray(RNG.uniform(-3.0, 3.0, 400))
    w = np.asarray(k.phi(r))
    np.testing.assert_array_equal(w, np.asarray(k.phi(-r)))
    assert np.all(w >= 0.0)
    outside = np.abs(np.asarray(r)) >= k.support / 2
    np.testing.assert_array_equal(w[outside], np.zeros(int(outside.sum())))


# --------------------------------------------------------------------------------------------
# moment identities
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(KERNELS))
@given(r=OFFSET)
def test_kernel_moments(name, r):
    """Moment conditions: sum phi = 1, first moment 0, sum phi^2 = 3/8 (Peskin4) or 1/2 (Roma3), Peskin4 even 1/2."""
    k = KERNELS[name]
    m = {key: float(v[0]) for key, v in kernel_moments(k, jnp.asarray([r])).items()}
    j, z, w = _terms(k, r)
    n = k.support
    assert_roundoff(m["sum"] - 1.0, scale=float(np.sum(np.abs(w))), n_ops=n, dtype="float64", label=f"{name}_sum")
    assert_roundoff(m["first"], scale=float(np.sum(np.abs(z * w))), n_ops=n, dtype="float64", label=f"{name}_first")
    assert_roundoff(
        m["square"] - SQUARE[name], scale=float(np.sum(w * w)), n_ops=n, dtype="float64", label=f"{name}_square"
    )
    if name == "peskin4":
        even = w[j % 2 == 0]
        assert_roundoff(m["even_minus_half"], scale=float(np.sum(even)), n_ops=n, dtype="float64", label="peskin4_even")


@pytest.mark.parametrize("name", list(KERNELS))
def test_kernel_moments_dense_sweep(name):
    """Section 11 item 8 sweep over 10000 uniform offsets: the moment identities hold at round-off for every offset."""
    k = KERNELS[name]
    r = jnp.linspace(0.0, 1.0, 10000, endpoint=False)
    m = kernel_moments(k, r)
    n = k.support
    for key, target in (("sum", 1.0), ("first", 0.0), ("square", SQUARE[name])):
        defect = float(jnp.max(jnp.abs(m[key] - target)))
        # scale: summed term magnitudes, at most 1 (sum), support/2 (first), 1 (square) for kernels bounded by 1
        scale = n / 2 if key == "first" else 1.0
        assert_roundoff(defect, scale=scale, n_ops=n, dtype="float64", label=f"{name}_{key}_sweep")
    if name == "peskin4":
        defect = float(jnp.max(jnp.abs(m["even_minus_half"])))
        assert_roundoff(defect, scale=1.0, n_ops=n, dtype="float64", label="peskin4_even_sweep")


def test_roma_even_odd_differs():
    """Negative control: Roma3 does not split the partition of unity evenly (even sum off 1/2 by 0.17)."""
    m = kernel_moments(Roma3(), jnp.linspace(0.0, 1.0, 1001))
    assert float(jnp.max(jnp.abs(m["even_minus_half"]))) > ROMA_EVEN_DEVIATION_MIN


def test_second_moment_reported():
    """The second moment sum (r - j)^2 phi is returned and equals the direct sum (Peskin4 at r = 0: 2 x 1/4 = 1/2)."""
    for name, k in KERNELS.items():
        r = RNG.uniform(0.0, 1.0, 7)
        m = kernel_moments(k, jnp.asarray(r))
        direct = np.array([np.sum(_terms(k, x)[1] ** 2 * _terms(k, x)[2]) for x in r])
        assert_array_roundoff(m["second"], direct, n_ops=2 * k.support + 1, dtype="float64", label=f"{name}_second")
    m0 = kernel_moments(Peskin4(), jnp.asarray([0.0]))
    assert_roundoff(float(m0["second"][0]) - 0.5, scale=0.5, n_ops=9, dtype="float64", label="peskin4_second_r0")


# --------------------------------------------------------------------------------------------
# C1 regularity
# --------------------------------------------------------------------------------------------

# breakpoints with a nonzero second-derivative jump (derivative jump closes at order 1) ...
ORDER1_BREAKPOINTS = [("peskin4", 0.0), ("peskin4", 2.0), ("roma3", 0.0), ("roma3", 0.5), ("roma3", 1.5)]


@pytest.mark.parametrize(("name", "b"), ORDER1_BREAKPOINTS)
def test_derivative_continuous_at_breakpoints(name, b):
    """C1 kernel: the jump phi'(b - e) - phi'(b + e) vanishes as e -> 0 at order 1 (no first-derivative jump)."""
    g = jax.grad(KERNELS[name].phi)
    es = [1e-2 / 2**k for k in range(5)]
    jumps = [abs(float(g(jnp.asarray(b - e)) - g(jnp.asarray(b + e)))) for e in es]
    assert_convergence_order(es, jumps, expected=1.0, reference_abs=1.0, label=f"{name}_c1_{b}")


def test_peskin4_smooth_at_unit_offset():
    """... and Peskin4 at |r| = 1, where both branches share the first derivative -1/2 exactly (jump at round-off)."""
    g = jax.grad(Peskin4().phi)
    for e in (1e-3, 1e-5):
        jump = float(g(jnp.asarray(1.0 - e)) - g(jnp.asarray(1.0 + e)))
        assert_roundoff(jump, scale=1.0, n_ops=10, dtype="float64", label=f"peskin4_c1_1_{e}")


# --------------------------------------------------------------------------------------------
# abstractness, shape, dtype, jit, vmap, AD, retracing
# --------------------------------------------------------------------------------------------


def test_abstract_kernel_not_instantiable():
    """AbstractDeltaKernel declares phi abstract and support as an abstract class variable."""
    with pytest.raises(TypeError):
        AbstractDeltaKernel()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", list(KERNELS))
def test_shape_dtype_jit_vmap(name, dtype):
    """The kernel keeps shape and dtype (float32 stays float32); jit, vmap and eager agree; moments keep dtype."""
    k = KERNELS[name]
    r = jnp.asarray(RNG.uniform(-2.5, 2.5, (3, 4, 5)), dtype=dtype)
    eager = k.phi(r)
    jitted = jax.jit(k.phi)(r)
    vm = jax.vmap(k.phi)(r)
    tag = str(np.dtype(dtype))
    assert eager.shape == (3, 4, 5)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=8, dtype=tag, label=f"{name}_jit_{tag}")
    assert_array_roundoff(vm, eager, n_ops=8, dtype=tag, label=f"{name}_vmap_{tag}")
    m = jax.jit(lambda x: kernel_moments(k, x))(r[0, 0])
    assert set(m) == {"sum", "first", "second", "square", "even_minus_half"}
    for v in m.values():
        assert v.shape == (5,)
        assert v.dtype == dtype


@pytest.mark.parametrize("name", list(KERNELS))
def test_check_grads_phi(name):
    """The kernel is C1 away from breakpoints: forward and reverse derivatives pass check_grads (order 1)."""
    k = KERNELS[name]
    r = jnp.asarray([-1.73, -1.21, -0.83, -0.31, 0.12, 0.44, 0.67, 1.07, 1.38, 1.81])
    check_grads(lambda x: k.phi(jnp.asarray(x)), (r,), order=1, modes=("fwd", "rev"))
    check_grads(lambda x: kernel_moments(k, jnp.asarray(x))["square"], (r,), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(r):
        return kernel_moments(Peskin4(), r)["sum"]

    jr = jax.jit(run)
    jr(jnp.zeros(4))
    jr(jnp.ones(4))


@pytest.mark.parametrize(
    ("name", "b", "slope"),
    [("peskin4", 1.0, -0.5), ("peskin4", -1.0, 0.5), ("roma3", 0.5, -1.0), ("roma3", -0.5, 1.0)],
)
def test_derivative_exact_at_breakpoint(name, b, slope):
    """Peskin 2002 / Roma, Peskin and Berger 1999: jax.grad at an exact breakpoint is the analytic derivative.

    phi is C^1, so the gradient at the breakpoint (Peskin4: -1/2 at |r| = 1; Roma3: -1 at |r| = 1/2) is the full
    one-sided derivative, not half of it.
    """
    kernel = {"peskin4": Peskin4(), "roma3": Roma3()}[name]
    g = float(jax.grad(kernel.phi)(jnp.asarray(b, jnp.float64)))
    assert_roundoff(abs(g - slope), scale=1.0, n_ops=8, dtype="float64", label=f"{name}.dphi.exact.{b}")

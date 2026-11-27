"""cfdlab.time.cfl: CFL and diffusion-number time-step controller (P02-C12).

Laws checked: the advective bound ``dt = cfl / max_pts sum_d |a_d| / h_d`` is the forward-Euler
stability limit of unsplit first-order upwind at ``cfl = 1`` (Courant, Friedrichs and Lewy 1928) and
scales as ``h``; the diffusive bound ``dt = number / (2 max nu sum_d 1/h_d^2)`` is the forward-Euler
limit of the 3-point second difference at ``number = 1`` and scales as ``h^2``; the controller takes
the minimum and switches regime at ``h* = 2 nu cfl / (number a)``; von Neumann amplification
factors at the controller step have ``|G| <= 1`` and exceed 1 at 1.05 times the step (negative
controls); ``controlled_dt`` is ``safety * model.max_stable_dt``. Plus the D4 unit-test checklist
(hand values, shapes and dtypes, vmap, jit versus eager, float32 preserved, ``check_grads``, no
retracing) and every section 2.2 ValueError rule. No reference-registry key is used (closed forms).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.symbols import analytic_symbol
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.problems import UpwindAdvection1D
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.time.cfl import CFLController, advective_dt, controlled_dt, diffusive_dt

pytestmark = pytest.mark.unit

LEVELS_2D = (16, 32, 64, 128, 256)
# Round-off operation count of one bound: |a_d| / h_d, the sum over d, the max, the final division.
BOUND_OPS = 4
# Number of von Neumann samples of (0, pi] (contract P02-C12).
N_THETA = 513


def _grid2d(n: int) -> UniformGrid:
    """Return the ``n x n`` uniform grid on ``[0, 1]^2``."""
    return UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)


def _speed2d(grid: UniformGrid):
    """Return the velocity ``(1 + 0.5 sin(2 pi x), 0.5)`` at cell centers, shape ``(n, n, 2)``."""
    xy = grid.coordinates("cell")
    ax = 1.0 + 0.5 * jnp.sin(2.0 * jnp.pi * xy[..., 0])
    return jnp.stack([ax, jnp.full_like(ax, 0.5)], axis=-1)


def _theta():
    """Return 513 samples of ``(0, pi]``."""
    return jnp.pi * jnp.arange(1, N_THETA + 1) / N_THETA


def test_advective_dt_scales_as_h():
    """CFL condition: dt = cfl / max sum_d |a_d|/h_d at round-off on every level, and dt is O(h)."""
    cfl = 0.8
    hs, dts = [], []
    for n in LEVELS_2D:
        g = _grid2d(n)
        a = np.asarray(_speed2d(g))
        h = g.spacing
        ref = cfl / float(np.max(np.abs(a[..., 0]) / h[0] + np.abs(a[..., 1]) / h[1]))
        dt = float(advective_dt(jnp.asarray(a), h, cfl))
        assert_roundoff(dt - ref, scale=dt, n_ops=BOUND_OPS, dtype="float64", label=f"advective_dt_n{n}")
        hs.append(h[0])
        dts.append(dt)
    assert_convergence_order(hs, dts, expected=1.0, reference_abs=dts[0], label="advective_dt_order")


def test_diffusive_dt_scales_as_h2():
    """Forward-Euler diffusion limit: dt = h^2/(4 nu) in 2D (1/(2 nu (2/h^2))) at round-off, O(h^2)."""
    nu, number = 0.01, 1.0
    hs, dts = [], []
    for n in LEVELS_2D:
        g = _grid2d(n)
        h = g.spacing[0]
        dt = float(diffusive_dt(jnp.full(g.shape, nu), g.spacing, number))
        ref = h**2 / (4.0 * nu)
        assert_roundoff(dt - ref, scale=ref, n_ops=BOUND_OPS, dtype="float64", label=f"diffusive_dt_n{n}")
        hs.append(h)
        dts.append(dt)
    assert_convergence_order(hs, dts, expected=2.0, reference_abs=dts[0], label="diffusive_dt_order")


@pytest.mark.parametrize(
    ("levels", "expected"), [((16, 32, 64), 1.0), ((4096, 8192, 16384), 2.0)], ids=["advective", "diffusive"]
)
def test_controller_switches_regime(levels, expected):
    """min(advective, diffusive): a = 1, nu = 1e-3, cfl = number = 1 switch at h* = 2 nu cfl/(number a) = 2e-3."""
    a, nu = 1.0, 1.0e-3
    ctrl = CFLController(cfl=1.0, diffusion_number=1.0)
    assert 2.0 * nu * ctrl.cfl / (ctrl.diffusion_number * a) == 2.0e-3
    hs, dts = [], []
    for n in levels:
        h = 1.0 / n
        dt = float(ctrl(jnp.full((n, 1), a), jnp.full((n,), nu), (h,)))
        active = h / a if h > 2.0e-3 else h**2 / (2.0 * nu)
        assert (h > 2.0e-3) == (expected == 1.0)
        assert_roundoff(dt - active, scale=active, n_ops=BOUND_OPS, dtype="float64", label=f"controller_n{n}")
        hs.append(h)
        dts.append(dt)
    assert_convergence_order(hs, dts, expected=expected, reference_abs=dts[0], label=f"controller_order{expected:g}")


def _upwind_gain(courant):
    """Return ``max_theta |1 - nu sigma(theta)|`` for forward Euler with first-order upwind."""
    sigma = analytic_symbol(UpwindDifference(order=1, axis=0, direction=1), _theta())
    return float(jnp.max(jnp.abs(1.0 - courant * sigma)))


def _diffusion_gain(r):
    """Return ``max_theta |1 + r sigma_2(theta)| = max |1 - 4 r sin^2(theta/2)|`` (3-point Laplacian)."""
    sigma = analytic_symbol(CentralDifference(order=2, axis=0, derivative=2), _theta())
    return float(jnp.max(jnp.abs(1.0 + r * sigma)))


def test_controlled_dt_is_stable():
    """Von Neumann: |G| <= 1 at the controller dt (upwind and diffusion); 1.05 x the bound gives |G| = 1.1."""
    n, a, nu = 64, 1.0, 1.0e-3
    h = 1.0 / n
    speed, diff = jnp.full((n, 1), a), jnp.full((n,), nu)
    # advection-dominated (h = 1/64 > h* = 2e-3): the controller returns the advective bound
    for cfl, gain_ref in ((1.0, None), (1.05, 1.1)):
        dt = float(CFLController(cfl=cfl, diffusion_number=1.0)(speed, diff, (h,)))
        gain = _upwind_gain(a * dt / h)
        if gain_ref is None:
            assert_roundoff(max(gain - 1.0, 0.0), scale=1.0, n_ops=8, dtype="float64", label="upwind_gain_cfl1")
        else:
            assert gain > 1.0
            assert_roundoff(gain - gain_ref, scale=gain_ref, n_ops=8, dtype="float64", label="upwind_gain_cfl1.05")
    # diffusion-dominated (h = 1/16384 < h*): r = nu dt / h^2 = number / 2
    n = 16384
    h = 1.0 / n
    speed, diff = jnp.full((n, 1), a), jnp.full((n,), nu)
    for number, gain_ref in ((1.0, None), (1.05, 1.1)):
        dt = float(CFLController(cfl=1.0, diffusion_number=number)(speed, diff, (h,)))
        assert dt < h / a
        gain = _diffusion_gain(nu * dt / h**2)
        if gain_ref is None:
            assert_roundoff(max(gain - 1.0, 0.0), scale=1.0, n_ops=8, dtype="float64", label="diffusion_gain_n1")
        else:
            assert gain > 1.0
            assert_roundoff(gain - gain_ref, scale=gain_ref, n_ops=8, dtype="float64", label="diffusion_gain_n1.05")


@pytest.mark.parametrize("safety", [0.25, 0.5, 1.0])
def test_controlled_dt_uses_model_bound(safety):
    """controlled_dt = safety * model.max_stable_dt (UpwindAdvection1D: h / a), dtype of the state."""
    model = UpwindAdvection1D(n=32, a=2.0)
    s = jnp.sin(2.0 * jnp.pi * model.grid.coordinates("cell")[..., 0])
    dt = controlled_dt(model, s, {}, safety)
    ref = float(model.max_stable_dt(s, {}))
    assert ref == (1.0 / 32) / 2.0
    assert dt.shape == ()
    assert dt.dtype == s.dtype
    assert_roundoff(float(dt) - safety * ref, scale=safety * ref, n_ops=1, dtype="float64", label="controlled_dt")
    s32 = s.astype(jnp.float32)
    assert controlled_dt(model, s32, {}, safety).dtype == jnp.float32


def test_hand_values():
    """Hand-computed bounds: rows (1, 2), (-3, 0.5) on h = (1/2, 1/4) give max(10, 8) = 10; nu (0.1, 0.2) on h = 1/2."""
    speed = jnp.asarray([[1.0, 2.0], [-3.0, 0.5]])
    assert_roundoff(
        float(advective_dt(speed, (0.5, 0.25), 0.8)) - 0.08, scale=0.08, n_ops=BOUND_OPS, dtype="float64", label="adv"
    )
    # number / (2 * 0.2 * 4) = number / 1.6
    nu = jnp.asarray([0.1, 0.2])
    assert_roundoff(
        float(diffusive_dt(nu, (0.5,), 0.8)) - 0.5, scale=0.5, n_ops=BOUND_OPS, dtype="float64", label="diff"
    )
    # the controller takes the smaller: min(0.8 / 10, 1 / 1.6) on the same 1D data reduced to one axis
    ctrl = CFLController(cfl=1, diffusion_number=1)
    assert isinstance(ctrl.cfl, float)
    assert isinstance(ctrl.diffusion_number, float)
    got = float(ctrl(jnp.asarray([[1.0], [-3.0]]), nu, (0.5,)))
    assert_roundoff(got - 1.0 / 6.0, scale=1.0 / 6.0, n_ops=BOUND_OPS, dtype="float64", label="ctrl_min")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_shapes_dtypes_jit_vmap(dtype):
    """Scalar output in the input dtype; jit equals eager; vmap over a batch of fields equals a loop."""
    key_a, key_n = jax.random.split(jax.random.key(0))
    speed = jax.random.uniform(key_a, (3, 8, 8, 2), dtype, minval=-2.0, maxval=2.0)
    nu = jax.random.uniform(key_n, (3, 8, 8), dtype, minval=0.1, maxval=1.0)
    spacing = (0.125, 0.25)
    ctrl = CFLController(cfl=0.9, diffusion_number=0.7)
    fns = {
        "advective": lambda a, d: advective_dt(a, spacing, 0.9),
        "diffusive": lambda a, d: diffusive_dt(d, spacing, 0.7),
        "controller": lambda a, d: ctrl(a, d, spacing),
    }
    for name, fn in fns.items():
        eager = fn(speed[0], nu[0])
        assert eager.shape == ()
        assert eager.dtype == dtype
        jitted = eqx.filter_jit(fn)(speed[0], nu[0])
        assert jitted.dtype == dtype
        assert_roundoff(float(jitted - eager), scale=float(eager), n_ops=BOUND_OPS, dtype=dtype, label=f"{name}_jit")
        mapped = jax.vmap(fn)(speed, nu)
        assert mapped.shape == (3,)
        assert mapped.dtype == dtype
        for i in range(3):
            ref = float(fn(speed[i], nu[i]))
            assert_roundoff(float(mapped[i]) - ref, scale=ref, n_ops=BOUND_OPS, dtype=dtype, label=f"{name}_vmap{i}")


def test_check_grads():
    """The bound is differentiable away from ties of the max: jvp and vjp match finite differences (check_grads)."""
    speed = jnp.asarray([[1.0, 0.3], [-2.5, 0.75], [0.4, -0.2]])
    nu = jnp.asarray([0.1, 0.35, 0.2])
    spacing = (0.5,)
    check_grads(lambda a: advective_dt(jnp.asarray(a), (0.5, 0.25), 0.8), (speed,), order=1, modes=("fwd", "rev"))
    check_grads(lambda d: diffusive_dt(jnp.asarray(d), spacing, 0.9), (nu,), order=1, modes=("fwd", "rev"))
    ctrl = CFLController(cfl=1.0, diffusion_number=1.0)
    check_grads(
        lambda a, d: ctrl(jnp.asarray(a), jnp.asarray(d), spacing), (speed[:, :1], nu), order=1, modes=("fwd", "rev")
    )
    # check_grads feeds NumPy arrays to its finite differences, hence the jnp.asarray wrappers.
    # closed form: d dt / d nu_max = -dt / nu_max at the maximizing point, zero elsewhere
    g = jax.grad(lambda d: diffusive_dt(d, spacing, 0.9))(nu)
    dt = float(diffusive_dt(nu, spacing, 0.9))
    assert_roundoff(float(g[1]) + dt / 0.35, scale=dt / 0.35, n_ops=8, dtype="float64", label="grad_nu_max")
    assert float(jnp.max(jnp.abs(g.at[1].set(0.0)))) == 0.0


def test_no_retracing():
    """Repeated jitted calls with the same shapes compile once (eqx.debug.assert_max_traces)."""
    ctrl = CFLController(cfl=0.5, diffusion_number=0.5)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(a, d):
        return ctrl(a, d, (0.1, 0.2)) + advective_dt(a, (0.1, 0.2), 0.5) + diffusive_dt(d, (0.1, 0.2), 0.5)

    for k in range(3):
        f(jnp.full((4, 4, 2), 1.0 + k), jnp.full((4, 4), 0.1 * (k + 1)))


_SPEED = jnp.ones((4, 2))
_NU = jnp.ones((4,))
_MODEL = UpwindAdvection1D(n=8)
_S = jnp.zeros((8,))
INVALID = [
    ("advective_cfl_zero", lambda: advective_dt(_SPEED, (0.1, 0.1), 0.0), "cfl"),
    ("advective_cfl_negative", lambda: advective_dt(_SPEED, (0.1, 0.1), -1.0), "cfl"),
    ("advective_cfl_nan", lambda: advective_dt(_SPEED, (0.1, 0.1), math.nan), "cfl"),
    ("advective_spacing_length", lambda: advective_dt(_SPEED, (0.1,), 1.0), "spacing"),
    ("diffusive_number_zero", lambda: diffusive_dt(_NU, (0.1,), 0.0), "number"),
    ("diffusive_number_negative", lambda: diffusive_dt(_NU, (0.1,), -0.5), "number"),
    ("diffusive_spacing_length", lambda: diffusive_dt(_NU, (0.1, 0.1), 1.0), "spacing"),
    ("controller_cfl_zero", lambda: CFLController(cfl=0.0, diffusion_number=1.0), "cfl"),
    ("controller_cfl_negative", lambda: CFLController(cfl=-0.1, diffusion_number=1.0), "cfl"),
    ("controller_number_zero", lambda: CFLController(cfl=1.0, diffusion_number=0.0), "number"),
    ("controller_number_negative", lambda: CFLController(cfl=1.0, diffusion_number=-2.0), "number"),
    (
        "controller_spacing_advective",
        lambda: CFLController(cfl=1.0, diffusion_number=1.0)(_SPEED, _NU, (0.1,)),
        "spacing",
    ),
    (
        "controller_spacing_diffusive",
        lambda: CFLController(cfl=1.0, diffusion_number=1.0)(_SPEED, _NU, (0.1, 0.1)),
        "spacing",
    ),
    ("safety_zero", lambda: controlled_dt(_MODEL, _S, {}, 0.0), "safety"),
    ("safety_negative", lambda: controlled_dt(_MODEL, _S, {}, -0.5), "safety"),
    ("safety_above_one", lambda: controlled_dt(_MODEL, _S, {}, 1.5), "safety"),
    ("safety_nan", lambda: controlled_dt(_MODEL, _S, {}, math.nan), "safety"),
]


@pytest.mark.parametrize(("rule", "build", "match"), INVALID, ids=[r[0] for r in INVALID])
def test_invalid_config_raises(rule, build, match):
    """Section 2.2 ValueError table: cfl <= 0, number <= 0, spacing length, safety outside (0, 1]."""
    with pytest.raises(ValueError, match=match):
        build()

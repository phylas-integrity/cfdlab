"""Unit tests of the Fourier symbols of the Phase 01 stencils (P01-C07).

Laws checked: the Fourier symbol of a shift-invariant operator (Vichnevetsky and Bowles 1982,
doi:10.1137/1.9781611970882), the Lele (1992, doi:10.1016/0021-9991(92)90324-R) compact symbol
and the upwind dissipation sign Re(-direction * sigma) <= 0.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.derivative import Stencil
from cfdlab.fd.symbols import analytic_symbol, measured_symbol, modified_wavenumber, weights_symbol
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_roundoff,
    roundoff_atol,
)

pytestmark = pytest.mark.unit

THETA = jnp.linspace(1e-3, jnp.pi, 513)
N_MEAS = 64

ALL: dict[str, Stencil] = {
    "central2": CentralDifference(order=2, axis=0),
    "central4": CentralDifference(order=4, axis=0),
    "central6": CentralDifference(order=6, axis=0),
    "central2_d2": CentralDifference(order=2, axis=0, derivative=2),
    "central4_d2": CentralDifference(order=4, axis=0, derivative=2),
    "central6_d2": CentralDifference(order=6, axis=0, derivative=2),
    "compact4": CompactDifference(order=4, axis=0),
    "compact6": CompactDifference(order=6, axis=0),
    "upwind1_p": UpwindDifference(order=1, axis=0, direction=1),
    "upwind1_m": UpwindDifference(order=1, axis=0, direction=-1),
    "upwind3_p": UpwindDifference(order=3, axis=0, direction=1),
    "upwind3_m": UpwindDifference(order=3, axis=0, direction=-1),
}
NONDISS = ["central2", "central4", "central6", "compact4", "compact6"]
UPWIND = [(1, 1), (1, -1), (3, 1), (3, -1)]
UPWIND_IDS = [f"q{q}d{d:+d}" for q, d in UPWIND]


def _width(s: Stencil) -> int:
    """Return the number of explicit stencil points."""
    return len(s.rhs_offsets) if isinstance(s, CompactDifference) else len(s.offsets)


def _scale(s: Stencil) -> float:
    """Contract scale: sum|w| (central, upwind) or sum|a_j| / (1 - 2 alpha) (compact)."""
    if isinstance(s, CompactDifference):
        alpha = float(s.lhs[0])
        return sum(abs(float(w)) for w in s.rhs_weights) / (1.0 - 2.0 * alpha)
    return sum(abs(float(w)) for w in s.weights)


def _meas_ops(s: Stencil) -> int:
    """Operation count of the measured path (10 n for the cyclic tridiagonal solve)."""
    return 10 * N_MEAS if isinstance(s, CompactDifference) else _width(s)


@pytest.mark.parametrize("name", list(ALL))
def test_analytic_matches_weights(name):
    """Closed-form symbol equals the symbol built from the exact weights (Lele 1992 sec. 3)."""
    s = ALL[name]
    a, w = analytic_symbol(s, THETA), weights_symbol(s, THETA)
    defect = float(jnp.max(jnp.abs(a - w)))
    print(f"analytic_vs_weights {name}: abs={defect:.3e} scale={_scale(s):.3e}")
    assert_roundoff(defect, scale=_scale(s), n_ops=_width(s), dtype="float64", label=f"sym_a_w_{name}")


@pytest.mark.parametrize("name", list(ALL))
def test_measured_matches_analytic(name):
    """The symbol measured by apply_periodic on cos/sin modes equals the analytic symbol."""
    s = ALL[name]
    theta, sig = measured_symbol(s, N_MEAS)
    ref = analytic_symbol(s, theta)
    assert theta.shape == (N_MEAS // 2,)
    np.testing.assert_array_equal(np.asarray(theta), 2 * np.pi * np.arange(1, N_MEAS // 2 + 1) / N_MEAS)
    defect = float(jnp.max(jnp.abs(sig - ref)))
    print(f"measured_vs_analytic {name}: abs={defect:.3e} scale={_scale(s):.3e}")
    assert_roundoff(defect, scale=_scale(s), n_ops=_meas_ops(s), dtype="float64", label=f"sym_meas_{name}")


@pytest.mark.parametrize("name", NONDISS)
def test_central_and_compact_nondissipative(name):
    """Central and compact first-derivative symbols are purely imaginary (no dissipation)."""
    s = ALL[name]
    _, meas = measured_symbol(s, N_MEAS)
    for label, sig, n_ops in (
        ("analytic", analytic_symbol(s, THETA), _width(s)),
        ("weights", weights_symbol(s, THETA), _width(s)),
        ("measured", meas, _meas_ops(s)),
    ):
        defect = float(jnp.max(jnp.abs(jnp.real(sig))))
        print(f"nondissipative {name} {label}: abs={defect:.3e} scale={_scale(s):.3e}")
        assert_roundoff(defect, scale=_scale(s), n_ops=n_ops, dtype="float64", label=f"sym_nd_{name}_{label}")


@pytest.mark.parametrize(("q", "d"), UPWIND, ids=UPWIND_IDS)
def test_upwind_real_part_nonpositive(q, d):
    """Upwind schemes are dissipative: Re(-direction * sigma) <= 0 (Vichnevetsky and Bowles 1982)."""
    s = UpwindDifference(order=q, axis=0, direction=d)
    _, meas = measured_symbol(s, N_MEAS)
    ana = analytic_symbol(s, THETA)
    for label, sig in (("analytic", ana), ("weights", weights_symbol(s, THETA)), ("measured", meas)):
        defect = max(float(jnp.max(jnp.real(-d * sig))), 0.0)
        print(f"upwind_re q={q} d={d} {label}: max(Re,0)={defect:.3e} scale=2")
        assert_roundoff(defect, scale=2.0, n_ops=_width(s), dtype="float64", label=f"sym_up_{q}_{d}_{label}")
    # strict form on the analytic samples, which all have theta >= 1e-3
    bound = -roundoff_atol(_width(s), 2.0, "float64")
    worst = float(jnp.max(jnp.real(-d * ana)))
    print(f"upwind_strict q={q} d={d}: max Re={worst:.3e} bound={bound:.3e}")
    assert bool(jnp.all(jnp.real(-d * ana) < bound))


SMALL = {
    "central2": (2, 7),
    "central4": (4, 6),
    "central6": (6, 4),
    "compact4": (4, 6),
    "compact6": (6, 4),
    "upwind1_p": (1, 7),
    "upwind1_m": (1, 7),
    "upwind3_p": (3, 7),
    "upwind3_m": (3, 7),
}


@pytest.mark.parametrize("name", list(SMALL))
def test_modified_wavenumber_small_theta(name):
    """|kappa(theta) - theta| = O(theta^(p+1)) for design order p (Lele 1992 sec. 3)."""
    s = ALL[name]
    order, levels = SMALL[name]
    theta = 0.4 / 2.0 ** jnp.arange(levels)
    err = jnp.abs(modified_wavenumber(s, theta) - theta)
    print(f"small_theta {name}: errs {float(err[0]):.2e}..{float(err[-1]):.2e} ref_abs=0.4")
    assert_convergence_order(
        np.asarray(theta),
        np.asarray(err),
        expected=float(order + 1),
        reference_abs=0.4,
        label=f"kappa_{name}",
        n_ops_hint=1,
    )


def test_hand_values():
    """Textbook values: central 2 sigma(pi/2) = i; compact 4 sigma(pi/2) = 1.5 i; upwind 1 sigma(pi) = 2."""
    half = jnp.array([jnp.pi / 2])
    assert_roundoff(
        float(jnp.abs(analytic_symbol(ALL["central2"], half)[0] - 1j)),
        scale=1.0,
        n_ops=2,
        dtype="float64",
        label="c2_hand",
    )
    assert_roundoff(
        float(jnp.abs(analytic_symbol(ALL["compact4"], half)[0] - 1.5j)),
        scale=1.5,
        n_ops=2,
        dtype="float64",
        label="k4_hand",
    )
    pi = jnp.array([jnp.pi])
    assert_roundoff(
        float(jnp.abs(analytic_symbol(ALL["upwind1_p"], pi)[0] - 2.0)),
        scale=2.0,
        n_ops=2,
        dtype="float64",
        label="u1_hand",
    )
    kappa = modified_wavenumber(ALL["central2"], half)[0]
    assert_roundoff(float(jnp.abs(kappa - 1.0)), scale=1.0, n_ops=2, dtype="float64", label="kappa_hand")


@pytest.mark.parametrize("name", ["central4_d2", "compact6", "upwind3_m"])
def test_shape_dtype_vmap_jit(name):
    """Shape, complex dtype, float32 stays float32, vmap and jit agree with eager (no retracing)."""
    s = ALL[name]
    t64 = jnp.linspace(0.1, 3.0, 7)
    t32 = t64.astype(jnp.float32)
    for fn in (analytic_symbol, weights_symbol):
        out = fn(s, t64)
        assert out.shape == (7,)
        assert out.dtype == jnp.complex128
        assert fn(s, t32).dtype == jnp.complex64

        @jax.jit
        @eqx.debug.assert_max_traces(max_traces=1)
        def jitted(t, fn=fn):
            return fn(s, t)

        assert_array_roundoff(jitted(t64), out, n_ops=2, dtype="float64", label=f"jit_{name}")
        jitted(t64 * 0.5)
        batched = jax.vmap(lambda t, fn=fn: fn(s, t))(t64.reshape(1, 7))
        assert_array_roundoff(batched[0], out, n_ops=2, dtype="float64", label=f"vmap_{name}")
    assert modified_wavenumber(ALL["central2"], t32).dtype == jnp.complex64


@pytest.mark.parametrize("name", ["central4", "compact6", "upwind3_p"])
def test_symbol_gradients(name):
    """The analytic symbol is differentiable in theta (forward and reverse mode)."""
    s = ALL[name]
    t = jnp.linspace(0.3, 2.5, 5)
    check_grads(lambda x: jnp.real(analytic_symbol(s, jnp.asarray(x))), (t,), order=1, modes=["fwd", "rev"])
    check_grads(lambda x: jnp.imag(analytic_symbol(s, jnp.asarray(x))), (t,), order=1, modes=["fwd", "rev"])


def test_invalid_configuration_raises():
    """Static misuse raises ValueError: kappa of a second derivative, odd or tiny n."""
    with pytest.raises(ValueError, match="first"):
        modified_wavenumber(ALL["central2_d2"], THETA)
    with pytest.raises(ValueError, match="even"):
        measured_symbol(ALL["central2"], 7)
    with pytest.raises(ValueError, match="even"):
        measured_symbol(ALL["central2"], 2)

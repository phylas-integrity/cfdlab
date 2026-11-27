"""Unit tests of the ideal-gas equation of state and the conservative/primitive maps (Toro 2009 doi:10.1007/b79761)."""

import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from jax.test_util import check_grads

from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.fv.laws import Euler1D
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
EULER = Euler1D(GAMMA)
LOGPOS = st.floats(-2.0, 2.0, allow_nan=False, allow_infinity=False, width=64)
VEL = st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False, width=64)


def _prim(d):
    """Return a fixed admissible primitive batch (rho, v_1..v_D, p) of shape (4, D + 2), nonzero velocities."""
    base = np.array(
        [
            [1.0, 0.3, -0.2, 0.7, 1.0],
            [0.125, -1.1, 0.4, 0.05, 0.1],
            [2.0, 2.5, 1.5, -3.0, 3.0],
            [0.5, 0.2, -4.0, 1.0, 0.2],
        ]
    )
    return np.concatenate([base[:, : 1 + d], base[:, -1:]], axis=1)


def _prim_scales(w):
    """Scales of a primitive round trip (contract section 12 P04-C01): rho, |v_d|, p + (gamma - 1) rho |v|^2."""
    rho, v, p = w[..., 0], w[..., 1:-1], w[..., -1]
    sp = p + (GAMMA - 1.0) * rho * np.sum(v * v, axis=-1)
    return np.concatenate([rho[..., None], np.abs(v), sp[..., None]], -1)


def _cons_scales(w, u):
    """Round-off scales of a conserved round trip (contract section 12 P04-C01): rho, |m_d|, E + rho |v|^2."""
    rho, v = w[..., 0], w[..., 1:-1]
    return np.concatenate([rho[..., None], np.abs(u[..., 1:-1]), (u[..., -1] + rho * np.sum(v * v, -1))[..., None]], -1)


def _assert_componentwise(a, b, scales, n_ops, dtype, label):
    """Per component c: max_points |a_c - b_c| at round-off of the summed scale of component c."""
    a, b, scales = np.asarray(a), np.asarray(b), np.asarray(scales)
    for c in range(a.shape[-1]):
        defect = float(np.max(np.abs(a[..., c] - b[..., c])))
        assert_roundoff(defect, scale=float(np.max(scales[..., c])), n_ops=n_ops, dtype=dtype, label=f"{label}[{c}]")


def test_hand_values():
    """Ideal gas by hand (gamma = 1.4, R = 1, rho = 2, p = 3): e = p/((gamma-1) rho) = 3.75, c^2 = 2.1, T = 1.5."""
    rho, p = jnp.array(2.0), jnp.array(3.0)
    e = float(EOS.internal_energy(rho, p))
    assert_roundoff(e - 3.75, scale=3.75, n_ops=3, dtype="float64", label="hand e")
    assert_roundoff(float(EOS.pressure(rho, jnp.array(3.75))) - 3.0, scale=3.0, n_ops=3, dtype="float64", label="p")
    assert_roundoff(float(EOS.sound_speed_sq(rho, p)) - 2.1, scale=2.1, n_ops=3, dtype="float64", label="hand c2")
    assert_roundoff(float(EOS.temperature(rho, p)) - 1.5, scale=1.5, n_ops=3, dtype="float64", label="hand T")


def test_cv_cp():
    """Ideal gas heat capacities: cv = R/(gamma - 1) = 2.5, cp = gamma R/(gamma - 1) = 3.5, Mayer cp - cv = R."""
    assert_roundoff(EOS.cv - 2.5, scale=2.5, n_ops=2, dtype="float64", label="cv")
    assert_roundoff(EOS.cp - 3.5, scale=3.5, n_ops=3, dtype="float64", label="cp")
    gas = IdealGas(1.67, 0.287)
    assert_roundoff(gas.cp - gas.cv - 0.287, scale=gas.cp + gas.cv, n_ops=6, dtype="float64", label="Mayer")
    assert isinstance(IdealGas(2, 1).gamma, float)
    assert isinstance(IdealGas(2, 1).gas_constant, float)


@given(lr=LOGPOS, v=VEL, lp=LOGPOS)
def test_d1_matches_euler1d(lr, v, lp):
    """D = 1: the maps equal Euler1D.to_primitive and from_primitive at round-off (scales of P04-C01, n_ops = 20)."""
    w = np.array([10.0**lr, v, 10.0**lp])
    u_ref = np.asarray(EULER.from_primitive(jnp.asarray(w)))
    u = np.asarray(primitive_to_conserved(EOS, jnp.asarray(w)))
    _assert_componentwise(u, u_ref, _cons_scales(w, u_ref), 20, "float64", "from_primitive vs Euler1D")
    w_ref = np.asarray(EULER.to_primitive(jnp.asarray(u_ref)))
    w2 = np.asarray(conserved_to_primitive(EOS, jnp.asarray(u_ref)))
    _assert_componentwise(w2, w_ref, _prim_scales(w), 20, "float64", "to_primitive vs Euler1D")


@pytest.mark.parametrize("d", [1, 2, 3])
def test_round_trip_fixed_states(d):
    """The primitive map is a bijection on admissible states: w -> u -> w at round-off (scales of P04-C01)."""
    w = _prim(d)
    u = primitive_to_conserved(EOS, jnp.asarray(w))
    back = conserved_to_primitive(EOS, u)
    _assert_componentwise(back, w, _prim_scales(w), 20, "float64", f"D={d} round trip")
    m = np.asarray(u)[:, 1:-1]
    assert_array_roundoff(m, w[:, :1] * w[:, 1:-1], n_ops=1, dtype="float64", label=f"D={d} m = rho v")


@pytest.mark.parametrize("d", [1, 2, 3])
def test_shapes_and_vmap(d):
    """Shape contract: (*pts, D + 2) in and out for D = 1, 2, 3; EOS methods keep (*pts); vmap equals the batch call."""
    w = jnp.asarray(_prim(d))
    u = primitive_to_conserved(EOS, w)
    assert u.shape == (4, d + 2)
    assert conserved_to_primitive(EOS, u).shape == (4, d + 2)
    grid = jnp.broadcast_to(u, (3, 2, 4, d + 2))
    assert conserved_to_primitive(EOS, grid).shape == (3, 2, 4, d + 2)
    for f in (EOS.pressure, EOS.internal_energy, EOS.sound_speed_sq, EOS.temperature):
        assert f(w[:, 0], w[:, -1]).shape == (4,)
    vm = jax.vmap(lambda x: conserved_to_primitive(EOS, x))(u)
    assert_array_roundoff(vm, conserved_to_primitive(EOS, u), n_ops=20, dtype="float64", label=f"D={d} vmap")
    vm2 = jax.vmap(lambda x: primitive_to_conserved(EOS, x))(w)
    assert_array_roundoff(vm2, u, n_ops=20, dtype="float64", label=f"D={d} vmap from")


def _apply_all(eos, w):
    u = primitive_to_conserved(eos, w)
    rho, p = w[..., 0], w[..., -1]
    e = eos.internal_energy(rho, p)
    w2 = conserved_to_primitive(eos, u)
    return (u, w2, e, eos.pressure(rho, e), eos.sound_speed_sq(rho, p), eos.temperature(rho, p))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("d", [1, 2, 3])
def test_dtype_jit(d, dtype):
    """Dtype-generic code: float32 stays float32, float64 stays float64, and jit equals eager at round-off."""
    dname = str(np.dtype(dtype))
    w = jnp.asarray(_prim(d), dtype=dtype)
    eager = _apply_all(EOS, w)
    jitted = eqx.filter_jit(_apply_all)(EOS, w)
    for a, b in zip(eager, jitted, strict=True):
        assert a.dtype == dtype
        assert b.dtype == dtype
        assert_array_roundoff(a, b, n_ops=20, dtype=dname, label=f"D={d} {dname} jit")


def test_no_retracing():
    """Static configuration: repeated calls with equal shapes and dtype trace once."""

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(w):
        return conserved_to_primitive(EOS, primitive_to_conserved(EOS, w))

    fj = jax.jit(f)
    w = jnp.asarray(_prim(2))
    for k in range(3):
        fj(w * (1.0 + 0.1 * k))


@pytest.mark.parametrize("d", [1, 2, 3])
def test_check_grads(d):
    """Smooth on admissible states: both maps and every EOS method pass check_grads (fwd and rev, order 2)."""
    # rho >= 0.5 rows: at rho = 0.125 the order-2 finite-difference truncation of check_grads (eps = 1e-4, a 1/rho^3
    # curvature) exceeds the built-in relative bound of check_grads (measured 1.28e-5 for D = 2), not a map defect.
    w = jnp.asarray(_prim(d)[[0, 2, 3]])
    u = primitive_to_conserved(EOS, w)
    j = jnp.asarray  # check_grads perturbs with NumPy arrays; the jaxtyping hook needs jax arrays
    check_grads(lambda a: primitive_to_conserved(EOS, j(a)), (w,), order=2, modes=["fwd", "rev"])
    check_grads(lambda a: conserved_to_primitive(EOS, j(a)), (u,), order=2, modes=["fwd", "rev"])
    rho, p = w[:, 0], w[:, -1]
    for f in (EOS.pressure, EOS.internal_energy, EOS.sound_speed_sq, EOS.temperature):
        check_grads(lambda a, b, f=f: f(j(a), j(b)), (rho, p), order=2, modes=["fwd", "rev"])


@pytest.mark.parametrize(
    ("rule", "build"),
    [
        ("gamma_one", lambda: IdealGas(1.0, 1.0)),
        ("gamma_below_one", lambda: IdealGas(0.5, 1.0)),
        ("gas_constant_zero", lambda: IdealGas(1.4, 0.0)),
        ("gas_constant_negative", lambda: IdealGas(1.4, -1.0)),
        ("c2p_ncomp_2", lambda: conserved_to_primitive(EOS, jnp.ones((4, 2)))),
        ("c2p_ncomp_6", lambda: conserved_to_primitive(EOS, jnp.ones((4, 6)))),
        ("p2c_ncomp_2", lambda: primitive_to_conserved(EOS, jnp.ones((4, 2)))),
        ("p2c_ncomp_6", lambda: primitive_to_conserved(EOS, jnp.ones((4, 6)))),
    ],
)
def test_invalid_config_raises(rule, build):
    """Section 2.3 rules: IdealGas gamma <= 1 or gas_constant <= 0, and a trailing axis not in (3, 4, 5), raise."""
    with pytest.raises(ValueError, match=r"gamma must be > 1|gas_constant must be > 0|trailing axis"):
        build()

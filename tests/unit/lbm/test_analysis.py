"""cfdlab.lbm.analysis: Newton steady states, Prony acoustic frequencies, Fourier coefficients (fast-tier unit tests).

``steady_state`` is checked on the D2Q9 TRT channel with the magic parameter ``Lambda = 3/16`` (Ginzburg, Verhaeghe
and d'Humieres 2008b) at ``H = 4``, through a test-local final model from the ``lb_model`` fixture (the registered
rows land in step 8). ``acoustic_frequency`` and ``fourier_coefficient`` are checked on synthetic series with closed
forms. All three are NumPy forward-only diagnostics (contract section 6): no AD claim, no jit or vmap through them.
The Prony prediction residual is returned and logged with ``record_property`` only, never asserted (contract
revision 3, review 2 gap 1). Contract: docs/design/phase-08.md sections 2.2, 3.7 and 9.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.lbm.analysis import SteadyState, acoustic_frequency, fourier_coefficient, steady_state
from cfdlab.lbm.boundaries import HalfwayBounceBack
from cfdlab.lbm.collision import TRT
from cfdlab.lbm.lattices import d2q9, equilibrium
from cfdlab.testing.tolerances import assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

H = 4
TAU = 0.8
U_MAX = 0.01
MAGIC = 3 / 16


def _channel(lb_model, tau=TAU, rho_wall=1.0):
    """Force-driven D2Q9 TRT magic channel, bounce-back walls on axis 1 (contract 3.8 ``poiseuille_setup``).

    The grid is (2, H), not (1, H): the base model rejects shape entries below 2 (contract 2.2 table); the flow is
    uniform along the periodic axis 0, so the steady state is the same.
    """
    lat = d2q9()
    nu = (tau - 0.5) / 3.0
    g = 8.0 * nu * U_MAX / H**2
    walls = (HalfwayBounceBack(1, 0, rho_wall=rho_wall), HalfwayBounceBack(1, 1, rho_wall=rho_wall))
    model = lb_model(lat, TRT(lat, tau, magic=MAGIC), (2, H), walls)
    params = {"force": jnp.asarray([g, 0.0])}
    y = np.arange(H, dtype=np.float64)
    u_exact = (g / (2.0 * nu)) * (y + 0.5) * (H - 0.5 - y)
    return model, params, u_exact


def _rest(model, dtype=jnp.float64):
    shape = model.shape
    rho = jnp.ones(shape, dtype=dtype)
    u = jnp.zeros((*shape, model.lattice.d), dtype=dtype)
    return equilibrium(model.lattice, rho, u)


def _jacobian(model, f, params):
    n = f.size

    def step(x):
        return model.lattice_step(x.reshape(f.shape), 0.0, params).ravel()

    return np.asarray(jax.jacfwd(step)(f.ravel())).reshape(n, n)


# --------------------------------------------------------------------------------------------
# steady_state
# --------------------------------------------------------------------------------------------


@pytest.fixture
def solved(lb_model):
    """Return the channel model, params, exact profile, rest state and its steady state."""
    model, params, u_exact = _channel(lb_model)
    f0 = _rest(model)
    return model, params, u_exact, f0, steady_state(model, f0, params)


def test_steady_state_is_fixed_point(solved):
    """Newton converges to a fixed point G(f) = f of the step map: max |G(f) - f| at round-off (scale max |f|)."""
    model, params, _, _, ss = solved
    assert isinstance(ss, SteadyState)
    f = ss.f
    n_ops = model.ops_per_step()
    scale = float(jnp.max(jnp.abs(f)))
    assert_roundoff(float(ss.residual), scale=scale, n_ops=n_ops, dtype="float64", label="ss_residual")
    moved = float(jnp.max(jnp.abs(model.lattice_step(f, 0.0, params) - f)))
    assert_roundoff(moved, scale=scale, n_ops=n_ops, dtype="float64", label="ss_one_more_step")
    assert ss.iterations == 6


def test_steady_state_conserves_mass(solved):
    """The mass border 1^T f = m_0 of the bordered Newton system keeps the initial total mass (round-off)."""
    _, _, _, f0, ss = solved
    m0 = float(jnp.sum(f0))
    defect = float(jnp.sum(ss.f)) - m0
    assert_roundoff(defect, scale=float(jnp.sum(jnp.abs(ss.f))), n_ops=ss.f.size, dtype="float64", label="ss_mass")


def test_steady_state_forward_scale_and_nnz(solved):
    """forward_scale = ||pinv(A)||_inf max(|J||f| + |f|) is positive; J couples one node's q populations (nnz 9)."""
    _, _, _, _, ss = solved
    assert_positive([ss.forward_scale], scale=1.0, label="ss_forward_scale")
    assert ss.max_row_nnz == 9


def test_steady_state_matches_magic_profile(solved):
    """TRT with Lambda = 3/16 makes halfway bounce-back Poiseuille exact (Ginzburg et al. 2008b eq. 2.31).

    Round-off scale q s_fwd, n_ops = 2 max_row_nnz (contract P08-C04).
    """
    model, params, u_exact, _, ss = solved
    u = np.asarray(model.velocity(ss.f, params))[..., 0]
    err = float(np.max(np.abs(u - u_exact[None, :])))
    q = model.lattice.q
    assert_roundoff(err, scale=q * ss.forward_scale, n_ops=2 * ss.max_row_nnz, dtype="float64", label="ss_profile")


def test_bordered_system_full_column_rank(solved):
    """A = [J - I; 1^T] has full column rank (the mass border removes the conserved-mass null direction of I - J)."""
    model, params, _, _, ss = solved
    jac = _jacobian(model, ss.f, params)
    n = jac.shape[0]
    a = np.vstack([jac - np.eye(n), np.ones((1, n))])
    assert np.linalg.matrix_rank(jac - np.eye(n)) < n
    assert np.linalg.matrix_rank(a) == n


def test_steady_state_float32_stays_float32(lb_model):
    """float32 populations in, float32 populations out; the float64 Newton result rounded once (round-off)."""
    model, params, _ = _channel(lb_model)
    ss64 = steady_state(model, _rest(model), params)
    ss32 = steady_state(model, _rest(model, jnp.float32), params)
    assert ss32.f.dtype == jnp.float32
    assert ss32.f.shape == (*model.shape, model.lattice.q)
    err = float(jnp.max(jnp.abs(ss32.f.astype(jnp.float64) - ss64.f)))
    scale = float(jnp.max(jnp.abs(ss64.f)))
    assert_roundoff(err, scale=scale, n_ops=model.ops_per_step(), dtype="float32", label="ss_float32")


def _invalid_max_iter(mk):
    model, params, _ = _channel(mk)
    steady_state(model, _rest(model), params, max_iter=0)


def _invalid_mass(mk):
    model, params, _ = _channel(mk)
    steady_state(model, jnp.zeros((*model.shape, model.lattice.q)), params)


def _invalid_shape(mk):
    model, params, _ = _channel(mk)
    steady_state(model, jnp.ones((3, H, model.lattice.q)), params)


def _invalid_size(mk):
    lat = d2q9()
    shape = (4, 114)  # 4 * 114 * 9 = 4104 unknowns > 4096
    model = mk(lat, TRT(lat, TAU), shape, (HalfwayBounceBack(1, 0), HalfwayBounceBack(1, 1)))
    steady_state(model, _rest(model), {})


INVALID = {
    "max_iter": ("max_iter", _invalid_max_iter),
    "zero_mass": ("mass", _invalid_mass),
    "f0_shape": ("f0", _invalid_shape),
    "unknowns": ("unknowns", _invalid_size),
    "series_short": ("series", lambda mk: acoustic_frequency(jnp.ones(3))),
    "series_zero": ("series", lambda mk: acoustic_frequency(jnp.zeros(16))),
    "wavenumber_index": ("wavenumber_index", lambda mk: fourier_coefficient(jnp.ones(8), 5)),
    "wavenumber_negative": ("wavenumber_index", lambda mk: fourier_coefficient(jnp.ones(8), -1)),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(lb_model, rule):
    """Invalid configuration raises ValueError naming the field (contract section 2.2 ValueError table)."""
    field, build = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build(lb_model)


def test_int_config_accepted(lb_model):
    """Integer tau and rho_wall are coerced: the steady state equals the float configuration bitwise."""
    model_i, params, _ = _channel(lb_model, tau=1, rho_wall=1)
    model_f, _, _ = _channel(lb_model, tau=1.0, rho_wall=1.0)
    a = steady_state(model_i, _rest(model_i), params, max_iter=2)
    b = steady_state(model_f, _rest(model_f), params, max_iter=2)
    assert np.array_equal(np.asarray(a.f), np.asarray(b.f))
    assert a.iterations == 2


# --------------------------------------------------------------------------------------------
# acoustic_frequency (two-mode Prony)
# --------------------------------------------------------------------------------------------

N_T = 128
OMEGA = 0.3


def _damped(dtype=jnp.float64):
    t = np.arange(N_T, dtype=np.float64)
    return jnp.asarray(np.exp(-0.01 * t) * np.cos(OMEGA * t + 0.2), dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_acoustic_frequency_damped_wave(record_property, dtype):
    """Prony two-mode linear prediction recovers w of a damped cosine exp(-g t) cos(w t + phi) at round-off.

    The series obeys a_{t+2} = 2 e^-g cos(w) a_{t+1} - e^-2g a_t exactly, so the roots are exp(-g +- i w)
    (scale w, n_ops n_t). The prediction residual is logged, not asserted (review 2 gap 1).
    """
    tag = np.dtype(dtype).name
    omega, residual = acoustic_frequency(_damped(dtype))
    assert isinstance(omega, float)
    assert isinstance(residual, float)
    record_property(f"prony_residual_{tag}", residual)
    assert_roundoff(omega - OMEGA, scale=OMEGA, n_ops=N_T, dtype=tag, label=f"prony_omega_{tag}")


def test_acoustic_frequency_pure_cosine(record_property):
    """Undamped cos(w t): roots exp(+- i w) on the unit circle, p_1 = 2 cos w, p_0 = -1; returns w = 1/2."""
    t = np.arange(64, dtype=np.float64)
    omega, residual = acoustic_frequency(jnp.asarray(np.cos(0.5 * t)))
    record_property("prony_residual_cosine", residual)
    assert_roundoff(omega - 0.5, scale=0.5, n_ops=64, dtype="float64", label="prony_omega_cosine")


# --------------------------------------------------------------------------------------------
# fourier_coefficient
# --------------------------------------------------------------------------------------------

N_X = 16


def _wave(fn, m, dtype=jnp.float64):
    x = np.arange(N_X, dtype=np.float64)
    return jnp.asarray(fn(2.0 * math.pi * m * x / N_X), dtype=dtype)


@pytest.mark.parametrize(
    ("fn", "m", "index", "expected"),
    [
        (np.sin, 1, 1, -1j),
        (np.cos, 1, 1, 1.0 + 0j),
        (np.cos, 2, 2, 1.0 + 0j),
        (np.sin, 2, 1, 0j),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_fourier_coefficient_hand_values(fn, m, index, expected, dtype):
    """(2/n) sum_x v(x) exp(-i k x): sin -> -i, cos -> 1, orthogonal modes -> 0 (discrete orthogonality).

    Round-off scale (2/n) sum |v|, n_ops = n.
    """
    tag = np.dtype(dtype).name
    v = _wave(fn, m, dtype)
    c = fourier_coefficient(v, index)
    assert isinstance(c, complex)
    scale = 2.0 / N_X * float(np.sum(np.abs(np.asarray(v, np.float64))))
    label = f"fourier_{fn.__name__}{m}_{index}_{tag}"
    assert_roundoff(abs(c - expected), scale=scale, n_ops=N_X, dtype=tag, label=label)


def test_fourier_coefficient_default_index():
    """The default wavenumber index is 1: equal to the explicit call on a non-symmetric sample."""
    v = jnp.asarray(np.random.default_rng(0).standard_normal(N_X))
    assert fourier_coefficient(v) == fourier_coefficient(v, 1)

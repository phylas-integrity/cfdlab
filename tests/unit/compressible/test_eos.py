"""P04-C01: ideal-gas EOS round trips to round-off and the sound speed from its thermodynamic definition.

Laws checked: ``conserved_to_primitive`` and ``primitive_to_conserved`` are inverse bijections on admissible states
(``m = rho v``, ``E = p/(gamma - 1) + rho |v|^2/2``; Toro 2009 doi:10.1007/b79761, chapters 1 and 3); at constant
specific entropy the Gibbs relation ``T ds = de - (p/rho^2) drho`` gives ``c^2 = (dp/drho)_e + (p/rho^2)
(dp/de)_rho``, evaluated with ``jax.grad`` of ``IdealGas.pressure`` and compared with ``sound_speed_sq`` and with
``gamma p/rho`` written here; the sweep-law flux Jacobian at rest has the eigenvalues ``-c, 0 (D times), +c``.
Contract docs/design/phase-04.md section 12 P04-C01. No reference key is used.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given

from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.compressible.laws import EulerSweep2D, EulerSweep3D
from cfdlab.testing import strategies as S
from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
EOS = IdealGas(GAMMA, 1.0)
DIMS = [1, 2, 3]
N_OPS_ROUND_TRIP = 20
N_OPS_IDENTITY = 10
N_OPS_EIG = 200
N_FLOAT32_DRAWS = 50

P2C = jax.jit(lambda w: primitive_to_conserved(EOS, w))
C2P = jax.jit(lambda u: conserved_to_primitive(EOS, u))
PRIM_TRIP = jax.jit(lambda w: conserved_to_primitive(EOS, primitive_to_conserved(EOS, w)))
CONS_TRIP = jax.jit(lambda u: primitive_to_conserved(EOS, conserved_to_primitive(EOS, u)))
DP = jax.jit(jax.grad(EOS.pressure, argnums=(0, 1)))
C2 = jax.jit(EOS.sound_speed_sq)
E_INT = jax.jit(EOS.internal_energy)
SWEEPS = {2: EulerSweep2D(eos=EOS), 3: EulerSweep3D(eos=EOS)}
JAC = {d: jax.jit(jax.jacfwd(law.flux)) for d, law in SWEEPS.items()}


def _prim_scales(w):
    """Per-component scales of the primitive round trip: ``rho``, ``|v_d|``, ``p + (gamma - 1) rho |v|^2``."""
    w = np.asarray(w, np.float64)
    v = w[1:-1]
    return [w[0], *np.abs(v), w[-1] + (GAMMA - 1.0) * w[0] * float(np.sum(v * v))]


def _cons_scales(w, u):
    """Per-component scales of the conserved round trip: ``rho``, ``|m_d|``, ``E + rho |v|^2``."""
    w, u = np.asarray(w, np.float64), np.asarray(u, np.float64)
    v = w[1:-1]
    return [u[0], *np.abs(u[1:-1]), u[-1] + w[0] * float(np.sum(v * v))]


def _assert_components(got, want, scales, dtype, label):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    for c, scale in enumerate(scales):
        assert_roundoff(
            float(abs(got[c] - want[c])), scale=float(scale), n_ops=N_OPS_ROUND_TRIP, dtype=dtype, label=f"{label} {c}"
        )


@pytest.mark.parametrize("ndim", DIMS)
def test_round_trip_primitive_compressible(ndim):
    """``conserved_to_primitive(primitive_to_conserved(w)) = w`` to round-off (200 draws of admissible states)."""

    @given(S.admissible_gas_states(ndim))
    def check(w):
        _assert_components(PRIM_TRIP(jnp.asarray(w)), w, _prim_scales(w), "float64", f"primitive trip {ndim}D")

    check()


@pytest.mark.parametrize("ndim", DIMS)
def test_round_trip_conserved_compressible(ndim):
    """``primitive_to_conserved(conserved_to_primitive(u)) = u`` for ``u = primitive_to_conserved(w)`` (200 draws)."""

    @given(S.admissible_gas_states(ndim))
    def check(w):
        u = P2C(jnp.asarray(w))
        _assert_components(CONS_TRIP(u), u, _cons_scales(w, u), "float64", f"conserved trip {ndim}D")

    check()


def _check_jacobian_at_rest(ndim, rho, p):
    """Eigenvalues of ``df/du`` at ``v = 0`` against ``-c, 0 (ndim times), +c``; Bauer-Fike scale ``kappa(V) |A|``."""
    w = np.zeros(ndim + 2)
    w[0], w[-1] = rho, p
    a = np.asarray(JAC[ndim](P2C(jnp.asarray(w))), np.float64)
    lam, vecs = np.linalg.eig(a)
    c = float(np.sqrt(GAMMA * p / rho))
    want = np.array([-c, *([0.0] * ndim), c])
    order = np.argsort(lam.real)
    scale = float(np.linalg.cond(vecs) * np.linalg.norm(a, 2))
    defect = float(np.max(np.abs(lam[order] - want)))
    assert_roundoff(defect, scale=scale, n_ops=N_OPS_EIG, dtype="float64", label=f"Jacobian eigenvalues {ndim}D")


@given(S.admissible_gas_states(1))
def test_sound_speed_identity_compressible(w):
    """Sound speed from the Gibbs relation equals ``sound_speed_sq`` and ``gamma p/rho`` (200 draws).

    ``c^2 = (dp/drho)_e + (p/rho^2)(dp/de)_rho`` with ``jax.grad`` of ``IdealGas.pressure``; the sweep-law flux
    Jacobian at rest has eigenvalues ``-c, 0, +c`` (Bauer-Fike scale, ``n_ops = 200``).

    Scale ``|dp/drho| + (p/rho^2)|dp/de| + gamma p/rho`` (summed term magnitudes), ``n_ops = 10``.
    """
    rho, p = float(w[0]), float(w[-1])
    e = E_INT(jnp.asarray(rho), jnp.asarray(p))
    dp_drho, dp_de = (float(a) for a in DP(jnp.asarray(rho), e))
    c2_def = dp_drho + (p / rho**2) * dp_de
    scale = abs(dp_drho) + (p / rho**2) * abs(dp_de) + GAMMA * p / rho
    c2_eos = float(C2(jnp.asarray(rho), jnp.asarray(p)))
    assert_roundoff(c2_def - c2_eos, scale=scale, n_ops=N_OPS_IDENTITY, dtype="float64", label="c2 vs sound_speed_sq")
    assert_roundoff(c2_def - GAMMA * p / rho, scale=scale, n_ops=N_OPS_IDENTITY, dtype="float64", label="c2 vs g p/rho")
    for ndim in SWEEPS:
        _check_jacobian_at_rest(ndim, rho, p)


def _float32_draws(ndim):
    """50 fixed admissible primitive states in the ``admissible_gas_states`` ranges (``numpy`` seed ``ndim``)."""
    rng = np.random.default_rng(ndim)
    rho = 10.0 ** rng.uniform(-2.0, 2.0, N_FLOAT32_DRAWS)
    p = 10.0 ** rng.uniform(-2.0, 2.0, N_FLOAT32_DRAWS)
    v = rng.uniform(-10.0, 10.0, (N_FLOAT32_DRAWS, ndim))
    return np.concatenate([rho[:, None], v, p[:, None]], axis=-1)


@pytest.mark.parametrize("ndim", DIMS)
def test_round_trip_float32_compressible(ndim):
    """Both round trips in float32 (float32 tolerances, unit round-off 6.0e-8): outputs stay float32."""
    for w in _float32_draws(ndim):
        w32 = jnp.asarray(w, jnp.float32)
        w_back = PRIM_TRIP(w32)
        assert w_back.dtype == jnp.float32
        w_ref = np.asarray(w32, np.float64)
        _assert_components(w_back, w_ref, _prim_scales(w_ref), "float32", f"float32 primitive trip {ndim}D")
        u32 = P2C(w32)
        u_back = CONS_TRIP(u32)
        assert u32.dtype == jnp.float32
        assert u_back.dtype == jnp.float32
        u_ref = np.asarray(u32, np.float64)
        _assert_components(u_back, u_ref, _cons_scales(w_ref, u_ref), "float32", f"float32 conserved trip {ndim}D")
        assert C2P(u32).dtype == jnp.float32

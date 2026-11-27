"""Unit tests for cfdlab.dg.limiters: the TVB minmod limiter (P07-C08 gate file, contract sections 3.15 and 8).

Cockburn and Shu 1989 (doi:10.1090/S0025-5718-1989-0983311-4) and Shu 1987 (doi:10.1090/S0025-5718-1987-0890256-5):
with M >= sup|u''| the modified minmod leaves smooth extrema alone (bitwise), M = 0 clips them, a step is flagged.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff

pytestmark = pytest.mark.unit

# sup |u''| of 0.5 + sin(2 pi x) + 0.3 cos(4 pi x + 0.7), bounded by the Fourier coefficients (section 3.15).
M_SMOOTH = (2.0 * np.pi) ** 2 * (1.0 + 0.3 * 4.0)


def _smooth(x):
    return 0.5 + jnp.sin(2.0 * jnp.pi * x) + 0.3 * jnp.cos(4.0 * jnp.pi * x + 0.7)


def _state(mesh, fn, dtype=jnp.float64):
    """Nodal data (K, p + 1, 1) of fn at the DG nodes."""
    return fn(mesh.coordinates("dof").astype(dtype))


def _means(mesh, s):
    return jnp.einsum("i,kic->kc", mesh.reference.mean_weights.astype(s.dtype), s)


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("k", [16, 32, 64, 128, 256])
def test_inactive_on_smooth(p, k):
    """TVB modification (Shu 1987): with M = sup|u''| no smooth cell is flagged and the data is returned bitwise."""
    mesh = DGMesh1D(k, p, 0.0, 1.0)
    s = _state(mesh, _smooth)
    out, flags = TVBLimiter(M_SMOOTH)(s, mesh)
    assert flags.shape == (k, 1)
    assert flags.dtype == jnp.bool_
    assert int(jnp.sum(flags)) == 0
    assert bool(jnp.array_equal(out, s))


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("k", [16, 64, 256])
def test_pure_minmod_clips_extrema(p, k):
    """Negative control: M = 0 (pure minmod, TVD) flags the cells at the 4 or 5 smooth extrema and changes the data."""
    mesh = DGMesh1D(k, p, 0.0, 1.0)
    s = _state(mesh, _smooth)
    out, flags = TVBLimiter(0)(s, mesh)
    assert 4 <= int(jnp.sum(flags)) <= 5
    change = float(jnp.max(jnp.abs(out - s)))
    assert_positive([change], scale=float(jnp.max(jnp.abs(s))), label=f"limiter.minmod_change.p{p}.K{k}")
    unflagged = ~np.asarray(flags[:, 0])
    assert bool(jnp.array_equal(out[unflagged], s[unflagged]))


def test_mean_preserved():
    """The limiter conserves cell means (symmetric GLL weights: sum_j w_j r_j = 0), M = 0 on the smooth data."""
    for p in (1, 2, 3):
        for k in (16, 64, 256):
            mesh = DGMesh1D(k, p, 0.0, 1.0)
            s = _state(mesh, _smooth)
            out, _ = TVBLimiter(0.0)(s, mesh)
            ub = _means(mesh, s)
            assert_roundoff(
                float(jnp.max(jnp.abs(_means(mesh, out) - ub))),
                scale=float(jnp.max(jnp.abs(ub))),
                n_ops=2 * (p + 1),
                dtype="float64",
                label=f"limiter.mean.p{p}.K{k}",
            )


def test_step_flagged_hand_value():
    """A step at x = 1/2 (p = 2, K = 64, M = sup|u''|) flags exactly the cell holding the jump (element 31).

    By hand, element 31 has nodal values (0, 0, 1): mean 1/6, Legendre slope 1/h, neighbour slopes (5/6)/h and
    (1/6)/h, so minmod gives (1/6)/h and the limited values are 1/6 + r/12 = (1/12, 1/6, 1/4).
    """
    mesh = DGMesh1D(64, 2, 0.0, 1.0)
    s = _state(mesh, lambda x: jnp.where(x >= 0.5, 1.0, 0.0))
    out, flags = TVBLimiter(M_SMOOTH)(s, mesh)
    assert np.array_equal(np.flatnonzero(np.asarray(flags[:, 0])), [31])
    assert_array_roundoff(
        out[31, :, 0], np.array([1 / 12, 1 / 6, 1 / 4]), n_ops=12, dtype="float64", label="limiter.step_hand"
    )
    others = np.arange(64) != 31
    assert bool(jnp.array_equal(out[others], s[others]))


def test_components_limited_independently():
    """Component-wise limiting: a smooth component stays bitwise while a step component in the same state is flagged."""
    mesh = DGMesh1D(64, 2, 0.0, 1.0)
    s = jnp.concatenate([_state(mesh, _smooth), _state(mesh, lambda x: jnp.where(x >= 0.5, 1.0, 0.0))], axis=-1)
    out, flags = TVBLimiter(M_SMOOTH)(s, mesh)
    assert flags.shape == (64, 2)
    assert int(jnp.sum(flags[:, 0])) == 0
    assert int(jnp.sum(flags[:, 1])) == 1
    assert bool(jnp.array_equal(out[..., 0], s[..., 0]))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_and_jit_equals_eager(dtype):
    """Dtype contract: float32 stays float32 (float64 too); the jitted limiter equals the eager one."""
    mesh = DGMesh1D(16, 2, 0.0, 1.0)
    s = _state(mesh, _smooth, dtype)
    lim = TVBLimiter(0.0)
    out, flags = lim(s, mesh)
    assert out.dtype == dtype
    assert flags.dtype == jnp.bool_
    jout, jflags = eqx.filter_jit(lambda lm, u, m: lm(u, m))(lim, s, mesh)
    assert bool(jnp.array_equal(jflags, flags))
    tag = np.dtype(dtype).name
    assert_array_roundoff(jout, out, n_ops=12, dtype=tag, label=f"limiter.jit.{tag}")


def test_vmap_over_states():
    """The limiter batches over states: vmap equals the per-state loop (flags and values)."""
    mesh = DGMesh1D(16, 2, 0.0, 1.0)
    base = _state(mesh, _smooth)
    batch = jnp.stack([base, 2.0 * base, base + 0.1 * jnp.sin(7.0 * base)])
    out, flags = jax.vmap(lambda u: TVBLimiter(0.0)(u, mesh))(batch)
    for b in range(3):
        o, f = TVBLimiter(0.0)(batch[b], mesh)
        assert bool(jnp.array_equal(flags[b], f))
        assert_array_roundoff(out[b], o, n_ops=12, dtype="float64", label="limiter.vmap")


def test_check_grads_jvp():
    """Piecewise linear in u (Phase 03 decision (v)): jvp equals finite differences away from switches (order 1, fwd).

    The step data of test_step_flagged_hand_value keeps every minmod branch fixed under a 1e-3 perturbation.
    """
    mesh = DGMesh1D(64, 2, 0.0, 1.0)
    s = _state(mesh, lambda x: jnp.where(x >= 0.5, 1.0, 0.0) + 0.01 * jnp.sin(2.0 * jnp.pi * x))
    check_grads(jax.jit(lambda u: TVBLimiter(M_SMOOTH)(u, mesh)[0]), (s,), order=1, modes=("fwd",), eps=1e-3)


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    mesh = DGMesh1D(16, 1, 0.0, 1.0)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(u):
        return TVBLimiter(0.0)(u, mesh)[0]

    s = _state(mesh, _smooth)
    first = run(s)
    second = run(2.0 * s)
    assert_array_roundoff(second, 2.0 * first, n_ops=12, dtype="float64", label="limiter.retrace")


def test_int_config_accepted():
    """An int M is accepted and stored as float (static); int M = 0 behaves as M = 0.0."""
    lim = TVBLimiter(87)
    assert isinstance(lim.M, float)
    assert lim.M == 87.0
    mesh = DGMesh1D(16, 1, 0, 1)
    s = _state(mesh, _smooth)
    a, fa = TVBLimiter(0)(s, mesh)
    b, fb = TVBLimiter(0.0)(s, mesh)
    assert bool(jnp.array_equal(a, b))
    assert bool(jnp.array_equal(fa, fb))


def test_invalid_config_raises():
    """M < 0 raises ValueError naming M (contract section 2.2 table)."""
    with pytest.raises(ValueError, match="M"):
        TVBLimiter(-1.0)

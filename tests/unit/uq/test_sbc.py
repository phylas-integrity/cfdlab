"""cfdlab.uq.sbc: simulation-based calibration ranks (Phase 11 section 3.11, Talts et al. 2018)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.testing.tolerances import ToleranceError, assert_statistical
from cfdlab.uq.sbc import sbc_ranks

pytestmark = pytest.mark.unit

# Conjugate normal model, d = 2: theta ~ N(0, I), y = theta + SIG eps; exact posterior N(y / (1 + SIG^2), V I)
# with V = SIG^2 / (1 + SIG^2) (Gaussian conjugacy).
SIG = 0.5
V_POST = SIG**2 / (1.0 + SIG**2)
D = 2
L_DRAWS = 99
N_SIMS = 2000


def _prior(k):
    return jax.random.normal(k, (D,))


def _simulate(k, theta):
    return {"y": theta + SIG * jax.random.normal(k, theta.shape, theta.dtype)}


def _make_posterior(var_scale: float, shift: float):
    def post(k, data, n):
        y = data["y"]
        mean = y / (1.0 + SIG**2) + shift
        return mean + jnp.sqrt(V_POST * var_scale) * jax.random.normal(k, (n, y.shape[0]), y.dtype)

    return post


_EXACT = _make_posterior(1.0, 0.0)


def _assert_uniform(ranks, n_draws: int, tag: str) -> None:
    """Uniform law on {0, ..., L}: 10 equal bins of (L + 1) / 10 ranks have frequency 0.1, mean rank L / 2."""
    r = np.asarray(ranks)
    width = (n_draws + 1) // 10
    for j in range(r.shape[1]):
        for b in range(10):
            ind = ((r[:, j] >= b * width) & (r[:, j] < (b + 1) * width)).astype(float)
            assert_statistical(ind, target=0.1, label=f"sbc_{tag}_c{j}_bin{b}")
        assert_statistical(r[:, j] / n_draws, target=0.5, label=f"sbc_{tag}_c{j}_mean")


def test_hand_ranks_deterministic():
    """Rank definition of Talts et al. 2018 Algorithm 1: #{l : theta_l < theta_true} per component, in 0..L."""
    theta = jnp.asarray([0.25, -1.0, 10.0])

    def post(k, data, n):
        col = jnp.arange(n, dtype=jnp.float64) / n
        return jnp.stack([col, col - 2.0, col], axis=1)

    ranks = sbc_ranks(jax.random.key(0), lambda k: theta, lambda k, t: t, post, n_sims=3, n_draws=8)
    # draws l/8, l = 0..7: below 0.25 are l = 0, 1 -> 2; (l/8 - 2) < -1 for all l -> 8; all below 10 -> 8.
    expected = np.tile(np.asarray([2, 8, 8]), (3, 1))
    assert np.array_equal(np.asarray(ranks), expected)


def test_rank_extremes_zero_and_L():
    """Ranks span {0, ..., L}: theta below every draw gives 0, above every draw gives L (strict inequality)."""
    post = lambda k, data, n: jnp.zeros((n, 2))  # noqa: E731
    ranks = sbc_ranks(jax.random.key(1), lambda k: jnp.asarray([-1.0, 1.0]), lambda k, t: t, post, n_sims=4, n_draws=5)
    assert np.array_equal(np.asarray(ranks), np.tile(np.asarray([0, 5]), (4, 1)))
    tie = sbc_ranks(jax.random.key(1), lambda k: jnp.zeros((2,)), lambda k, t: t, post, n_sims=2, n_draws=5)
    assert np.array_equal(np.asarray(tie), np.zeros((2, 2), dtype=np.int64))


def test_key_schedule_matches_manual_loop():
    """Algorithm 1 key schedule: split(key, n_sims), each split in three (prior, data, posterior)."""
    key, n_sims = jax.random.key(3), 5
    ranks = sbc_ranks(key, _prior, _simulate, _EXACT, n_sims=n_sims, n_draws=7)
    manual = []
    for k in jax.random.split(key, n_sims):
        kp, kd, kq = jax.random.split(k, 3)
        th = _prior(kp)
        draws = _EXACT(kq, _simulate(kd, th), 7)
        manual.append(np.sum(np.asarray(draws) < np.asarray(th), axis=0))
    assert np.array_equal(np.asarray(ranks), np.stack(manual))


def test_ranks_uniform_exact_posterior():
    """SBC theorem (Talts et al. 2018, Theorem 1): exact posterior draws give ranks uniform on {0, ..., L}."""
    ranks = sbc_ranks(jax.random.key(5), _prior, _simulate, _EXACT, n_sims=N_SIMS, n_draws=L_DRAWS)
    assert ranks.shape == (N_SIMS, D)
    _assert_uniform(ranks, L_DRAWS, "exact")


def test_overconfident_posterior_detected():
    """Negative control (Talts et al. 2018): posterior variance / 4 gives U-shaped ranks, so uniformity fails."""
    ranks = sbc_ranks(jax.random.key(5), _prior, _simulate, _make_posterior(0.25, 0.0), n_sims=N_SIMS, n_draws=L_DRAWS)
    with pytest.raises(ToleranceError):
        _assert_uniform(ranks, L_DRAWS, "overconf")


def test_biased_posterior_detected():
    """Negative control: a posterior shifted by + sqrt(V) ranks theta_true low, so the mean rank / L is below 1/2."""
    post = _make_posterior(1.0, float(np.sqrt(V_POST)))
    ranks = sbc_ranks(jax.random.key(6), _prior, _simulate, post, n_sims=N_SIMS, n_draws=L_DRAWS)
    with pytest.raises(ToleranceError):
        assert_statistical(np.asarray(ranks[:, 0]) / L_DRAWS, target=0.5, label="sbc_biased_mean")


def test_shape_dtype_and_vmap_over_keys():
    """Shape contract (n_sims, d) integer ranks; vmap over outer keys equals a Python loop bitwise (integers)."""
    ranks = sbc_ranks(jax.random.key(2), _prior, _simulate, _EXACT, n_sims=6, n_draws=9)
    assert ranks.shape == (6, D)
    assert jnp.issubdtype(ranks.dtype, jnp.integer)
    keys = jax.random.split(jax.random.key(4), 3)
    vm = jax.vmap(lambda k: sbc_ranks(k, _prior, _simulate, _EXACT, n_sims=6, n_draws=9))(keys)
    assert vm.shape == (3, 6, D)
    loop = jnp.stack([sbc_ranks(k, _prior, _simulate, _EXACT, n_sims=6, n_draws=9) for k in keys])
    assert jnp.array_equal(vm, loop)


def test_jit_equals_eager_and_float32():
    """Jitted and eager calls agree bitwise (integer ranks); a float32 model gives the same integer rank contract."""
    eager = sbc_ranks(jax.random.key(8), _prior, _simulate, _EXACT, n_sims=10, n_draws=19)
    jitted = jax.jit(lambda k: sbc_ranks(k, _prior, _simulate, _EXACT, n_sims=10, n_draws=19))(jax.random.key(8))
    assert jnp.array_equal(eager, jitted)
    prior32 = lambda k: jax.random.normal(k, (D,), jnp.float32)  # noqa: E731
    r32 = sbc_ranks(jax.random.key(8), prior32, _simulate, _EXACT, n_sims=10, n_draws=19)
    assert jnp.issubdtype(r32.dtype, jnp.integer)
    assert r32.shape == (10, D)
    assert int(jnp.min(r32)) >= 0
    assert int(jnp.max(r32)) <= 19


def test_fixed_key_deterministic_and_keys_differ():
    """Explicit PRNG keys: the same key gives identical ranks; a different key gives different ranks."""
    a = sbc_ranks(jax.random.key(9), _prior, _simulate, _EXACT, n_sims=20, n_draws=19)
    b = sbc_ranks(jax.random.key(9), _prior, _simulate, _EXACT, n_sims=20, n_draws=19)
    c = sbc_ranks(jax.random.key(10), _prior, _simulate, _EXACT, n_sims=20, n_draws=19)
    assert jnp.array_equal(a, b)
    assert not jnp.array_equal(a, c)


def test_no_retrace_and_no_leaks():
    """A jitted SBC loop traces once over repeated keys (assert_max_traces) and leaks no tracers."""

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(k):
        return sbc_ranks(k, _prior, _simulate, _EXACT, n_sims=4, n_draws=9)

    with jax.checking_leaks():
        for s in range(3):
            run(jax.random.key(s)).block_until_ready()


def test_int_config_accepted():
    """Configuration n_sims and n_draws is int; numpy-derived ints give identical ranks."""
    a = sbc_ranks(jax.random.key(0), _prior, _simulate, _EXACT, n_sims=4, n_draws=9)
    b = sbc_ranks(jax.random.key(0), _prior, _simulate, _EXACT, n_sims=int(np.int64(4)), n_draws=int(np.int64(9)))
    assert jnp.array_equal(a, b)


@pytest.mark.parametrize(
    ("n_sims", "n_draws", "match"),
    [(0, 9, "n_sims"), (-2, 9, "n_sims"), (4, 0, "n_draws"), (4, -1, "n_draws")],
    ids=["n_sims_zero", "n_sims_negative", "n_draws_zero", "n_draws_negative"],
)
def test_invalid_config_raises(n_sims, n_draws, match):
    """ValueError rules of section 3.11: n_sims >= 1 and n_draws >= 1 (L >= 1 posterior draws per simulation)."""
    with pytest.raises(ValueError, match=match):
        sbc_ranks(jax.random.key(0), _prior, _simulate, _EXACT, n_sims=n_sims, n_draws=n_draws)


def test_posterior_shape_mismatch_raises():
    """The posterior sampler must return (L, d) draws for a (d,) prior sample; any other shape raises ValueError."""
    bad = lambda k, data, n: jnp.zeros((n, D + 1))  # noqa: E731
    with pytest.raises(ValueError, match="posterior_sample"):
        sbc_ranks(jax.random.key(0), _prior, _simulate, bad, n_sims=3, n_draws=5)
    with pytest.raises(ValueError, match="prior_sample"):
        sbc_ranks(jax.random.key(0), lambda k: jnp.zeros(()), lambda k, t: t, bad, n_sims=3, n_draws=5)

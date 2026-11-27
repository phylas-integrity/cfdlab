"""cfdlab.spectral.cases: factories, random initial fields and the five smoke cases (contract section 4).

Smoke cases run under 10 s (KICKOFF D1) with the section 4 configurations; the objective equals the
mean square of the final physical field of an independent run; the conserved totals and the steady state
are nonzero (non-vacuity of the CATALOG claims); the random fields have the stated amplitude, band and
divergence; invalid configuration raises.
"""

import math
import time

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.spectral.cases import (
    SPECTRAL_ENTRIES,
    make_burgers1d,
    make_kolmogorov2d,
    make_ks1d,
    make_rotational3d,
    make_vorticity2d,
    random_velocity3d,
    random_vorticity2d,
)
from cfdlab.spectral.fourier import FourierGrid, to_physical
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import ETDRK4

pytestmark = pytest.mark.unit

SMOKE_BUDGET_S = 10.0
SPECTRAL = registry.select(family="spectral")

# key -> (grid shape, period, dt, n_steps)
CONFIG = {
    "spectral.burgers1d": ((64,), 2 * math.pi, 0.01, 40),
    "spectral.ks1d": ((64,), 22.0, 0.05, 40),
    "spectral.ins2d.vorticity": ((32, 32), 2 * math.pi, 0.05, 16),
    "spectral.ins2d.kolmogorov": ((32, 32), 2 * math.pi, 0.01, 100),
    "spectral.ins3d.rotational": ((16, 16, 16), 2 * math.pi, 0.02, 50),
}
MEANS = {"spectral.burgers1d": [0.5], "spectral.ks1d": [0.3], "spectral.ins3d.rotational": [0.3, -0.2, 0.1]}


def _grid(shape: tuple[int, ...]) -> FourierGrid:
    d = len(shape)
    return FourierGrid(shape=shape, lower=(0.0,) * d, upper=(2 * math.pi,) * d)


@pytest.mark.parametrize("entry", SPECTRAL, ids=lambda e: e.metadata.key)
def test_smoke_case_runtime(entry):
    """Smoke case (build and objective rollout) runs under 10 s on CPU; the objective equals an independent run.

    The objective is mean(to_physical(s(T))^2) through checkpointed integrate; run_case integrates unrolled,
    so the two agree at round-off (n_ops = n_steps * ops_per_step).
    """
    t0 = time.perf_counter()
    case = entry.smoke_case()
    value = case.objective(case.state0)
    value.block_until_ready()
    elapsed = time.perf_counter() - t0
    assert elapsed < SMOKE_BUDGET_S, f"{entry.metadata.key}: {elapsed:.2f} s"
    assert value.shape == ()
    grid = case.model.grid
    ref = float(jnp.mean(to_physical(run_case(case), grid) ** 2))
    n_ops = case.n_steps * case.model.ops_per_step()
    assert_roundoff(abs(float(value) - ref), scale=ref, n_ops=n_ops, dtype="float64", label=f"{entry.metadata.key}:J")


@pytest.mark.parametrize("entry", SPECTRAL, ids=lambda e: e.metadata.key)
def test_smoke_configuration(entry):
    """Section 4 configurations: grid, period, two_thirds, ETDRK4 (16 points, radius 1) on linear_part, dt, steps."""
    shape, period, dt, n_steps = CONFIG[entry.metadata.key]
    case = entry.smoke_case()
    m = case.model
    assert m.grid.shape == shape
    assert m.grid.lengths() == (period,) * len(shape)
    assert m.dealias.rule == "two_thirds"
    assert isinstance(case.stepper, ETDRK4)
    assert (case.stepper.n_points, case.stepper.radius) == (16, 1.0)
    assert jnp.array_equal(case.stepper.linear.eigenvalues, m.linear_part().eigenvalues)
    assert (case.dt, case.n_steps, case.params) == (dt, n_steps, {})
    lead = (3,) if len(shape) == 3 else ()
    assert case.state0.shape == (*lead, *m.grid.spectral_shape())
    assert case.state0.dtype == jnp.complex128


@pytest.mark.parametrize("key", sorted(MEANS))
def test_conserved_totals_nonzero(key):
    """Non-vacuity of the conservation claims: the conserved means are 0.5, 0.3 and (0.3, -0.2, 0.1)."""
    case = registry.get(key).smoke_case()
    totals = case.model.conserved_totals(case.state0)
    assert_array_roundoff(totals, jnp.asarray(MEANS[key]), n_ops=64, dtype="float64", label=f"{key}:totals")


def test_kolmogorov_smoke_state():
    """Non-vacuity of steady_state: the laminar smoke state has max|s0| = chi / (nu kf) N^2 / 2 = 5120."""
    case = registry.get("spectral.ins2d.kolmogorov").smoke_case()
    smax = float(jnp.max(jnp.abs(case.state0)))
    assert_roundoff(abs(smax - 5120.0), scale=5120.0, n_ops=2 * 1024, dtype="float64", label="kolmogorov_s0")


def test_factories_defaults_and_overrides():
    """Factories default to the smoke models and accept the overrides used by later steps (N, nu, rule)."""
    assert make_burgers1d().nu == 0.02
    assert make_ks1d().grid.lengths() == (22.0,)
    assert make_kolmogorov2d().kf == 4
    assert make_rotational3d().grid.shape == (16, 16, 16)
    m = make_vorticity2d(n=16, nu=0.0, rule="none")
    assert (m.grid.shape, m.nu, m.dealias.rule) == ((16, 16), 0.0, "none")
    assert make_ks1d(n=128, length=60.0).grid.shape == (128,)
    assert len(SPECTRAL_ENTRIES) == 5


def test_random_vorticity2d():
    """R2(seed, k0, amp): max|omega| = amp, modes only on |n_x|, n_y <= k0 without the mean, deterministic in seed."""
    g = _grid((16, 16))
    s = random_vorticity2d(g, seed=4, k0=3, amp=8.0)
    assert s.shape == g.spectral_shape()
    w = to_physical(s, g)
    assert_roundoff(abs(float(jnp.max(jnp.abs(w))) - 8.0), scale=8.0, n_ops=32, dtype="float64", label="r2_amp")
    nx = np.abs(np.fft.fftfreq(16, 1 / 16))[:, None]
    ny = np.arange(9)[None, :]
    outside = (nx > 3) | (ny > 3)
    sa = np.abs(np.asarray(s))
    assert_roundoff(float(np.max(sa[outside])), scale=float(np.max(sa)), n_ops=32, dtype="float64", label="r2_band")
    assert_roundoff(float(sa[0, 0]), scale=float(np.max(sa)), n_ops=32, dtype="float64", label="r2_mean")
    assert jnp.array_equal(s, random_vorticity2d(g, seed=4, k0=3, amp=8.0))
    assert not jnp.array_equal(s, random_vorticity2d(g, seed=5, k0=3, amp=8.0))


def test_random_velocity3d():
    """R3(seed, k0, amp, mean): solenoidal, max|u - mean| = amp, the prescribed mean, deterministic in seed."""
    g = _grid((8, 8, 8))
    s = random_velocity3d(g, seed=7, k0=2, amp=2.0, mean=(0.3, -0.2, 0.1))
    assert s.shape == (3, 8, 8, 5)
    u = to_physical(s, g)
    mean = jnp.array([0.3, -0.2, 0.1])
    assert_array_roundoff(jnp.mean(u, axis=(1, 2, 3)), mean, n_ops=3 * 512, dtype="float64", label="r3_mean")
    dev = float(jnp.max(jnp.abs(u - mean[:, None, None, None])))
    assert_roundoff(abs(dev - 2.0), scale=2.0, n_ops=64, dtype="float64", label="r3_amp")
    k = [
        np.fft.fftfreq(8, 1 / 8)[:, None, None],
        np.fft.fftfreq(8, 1 / 8)[None, :, None],
        np.arange(5.0)[None, None, :],
    ]
    sn = np.asarray(s)
    div = np.max(np.abs(sum(k[d] * sn[d] for d in range(3))))
    scale = np.max(sum(np.abs(k[d]) * np.abs(sn[d]) for d in range(3)))
    assert_roundoff(float(div), scale=float(scale), n_ops=64, dtype="float64", label="r3_div")
    assert jnp.array_equal(s, random_velocity3d(g, seed=7, k0=2, amp=2.0, mean=(0.3, -0.2, 0.1)))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: random_vorticity2d(_grid((8,)), seed=0, k0=1, amp=1.0), "ndim"),
        (lambda: random_vorticity2d(_grid((8, 8)), seed=0, k0=0, amp=1.0), "k0"),
        (lambda: random_velocity3d(_grid((8, 8)), seed=0, k0=1, amp=1.0, mean=(0.0, 0.0, 0.0)), "ndim"),
        (lambda: random_velocity3d(_grid((8, 8, 8)), seed=0, k0=0, amp=1.0, mean=(0.0, 0.0, 0.0)), "k0"),
        (lambda: make_burgers1d(n=7), "even"),
        (lambda: make_vorticity2d(rule="three_halves", n=10), "three_halves"),
    ],
    ids=["r2_ndim", "r2_k0", "r3_ndim", "r3_k0", "factory_odd_n", "factory_rule"],
)
def test_invalid_config_raises(call, match):
    """Random fields need the right ndim and k0 >= 1; factories propagate the grid and rule ValueErrors."""
    with pytest.raises(ValueError, match=match):
        call()

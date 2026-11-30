"""cfdlab.ml.closures: flux-form learned closure, corrected stepper and solver-in-the-loop loss (section 3.11).

Measured runtime (loaded laptop, step 9): see the commit message; no case above 10 s.
"""

import inspect
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from jax.test_util import check_grads

from cfdlab.adjoint.checkpoint import Unrolled
from cfdlab.adjoint.taylor import select_h0, step_sequence, taylor_remainders
from cfdlab.fv.cases import make_model
from cfdlab.fv.models import BurgersRusanovPC
from cfdlab.ml.closures import (
    CorrectedStepper,
    FluxClosure,
    coarse_trajectories,
    fluctuation_energy,
    smooth_periodic_ic,
    solver_in_loop_loss,
    train_solver_in_loop,
)
from cfdlab.ml.layers import PeriodicConv1d
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff, assert_taylor_slopes
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

N = 16
H = 1.0 / N
DT = 0.25 / N  # Courant at most 0.25 max|u| (max|u| < 1 for the smooth ICs)
CLOSURE_OPS = 2 * 16 * 5 + 16  # two stacked convolutions of width 5 with 16 channels, tanh and the difference
PARAMS: dict[str, float] = {}


def _coarse():
    return make_model(BurgersRusanovPC, n=N, boundary="periodic")


def _closure(key: int = 0, out_scale: float = 0.01, n_channels: int = 16) -> FluxClosure:
    return FluxClosure(n_channels, 5, H, key=jax.random.key(key), out_scale=out_scale)


def _zero_closure() -> FluxClosure:
    c = _closure()
    return eqx.tree_at(lambda m: (m.conv2.weight, m.conv2.bias), c, (c.conv2.weight * 0.0, c.conv2.bias * 0.0))


def _u(key: int = 1, n: int = N, dtype=jnp.float64):
    x = (jnp.arange(n, dtype=dtype) + 0.5) / n
    return (0.5 + 0.2 * jnp.sin(2 * jnp.pi * x + 0.3 * key) + 0.05 * jnp.cos(6 * jnp.pi * x + 1.1)).astype(dtype)


def _hand_closure(w1: float, b1: float, w2: float, b2: float) -> FluxClosure:
    """One channel, kernel 1: F_{i+1/2} = w2 tanh(w1 u_i + b1) + b2."""
    c = FluxClosure(1, 1, H, key=jax.random.key(0))
    leaves = (jnp.full((1, 1, 1), w1), jnp.full((1,), b1), jnp.full((1, 1, 1), w2), jnp.full((1,), b2))
    return eqx.tree_at(lambda m: (m.conv1.weight, m.conv1.bias, m.conv2.weight, m.conv2.bias), c, leaves)


# ---------------------------------------------------------------- FluxClosure


def test_flux_closure_hand_case():
    """F = conv2(tanh(conv1(u))) and correction -(dt/h)(F_{i+1/2} - F_{i-1/2}), against NumPy (kernel 1)."""
    c = _hand_closure(0.7, -0.1, 0.3, 0.05)
    u = np.asarray(_u())
    f_ref = 0.3 * np.tanh(0.7 * u - 0.1) + 0.05
    corr_ref = -(DT / H) * (f_ref - np.roll(f_ref, 1))
    assert_array_roundoff(c.flux(jnp.asarray(u)), f_ref, n_ops=8, dtype="float64", label="closures.flux_hand")
    corr = c.correction(jnp.asarray(u), DT)
    assert corr.shape == (N,)
    assert_array_roundoff(corr, corr_ref, n_ops=12, dtype="float64", label="closures.correction_hand")


def test_flux_closure_composes_layers():
    """FluxClosure.flux is conv2(tanh(conv1(u[None])))[0] with conv1 scale 1 and conv2 scale out_scale."""
    key = jax.random.key(3)
    c = FluxClosure(4, 5, H, key=key, out_scale=0.5)
    k1, k2 = jax.random.split(key)
    conv1 = PeriodicConv1d(1, 4, 5, key=k1, scale=1.0)
    conv2 = PeriodicConv1d(4, 1, 5, key=k2, scale=0.5)
    np.testing.assert_array_equal(np.asarray(c.conv1.weight), np.asarray(conv1.weight))
    np.testing.assert_array_equal(np.asarray(c.conv2.weight), np.asarray(conv2.weight))
    assert c.h == H
    assert isinstance(c.h, float)
    u = _u()
    ref = conv2(jnp.tanh(conv1(u[None])))[0]
    assert_array_roundoff(c.flux(u), ref, n_ops=CLOSURE_OPS, dtype="float64", label="closures.flux_compose")


@pytest.mark.parametrize("key", [0, 1, 2])
def test_correction_zero_sum(key):
    """Telescoping sum of a flux difference: sum_i (F_{i+1/2} - F_{i-1/2}) = 0, so the closure conserves mass."""
    c = _closure(key, out_scale=1.0)
    u = _u(key)
    corr = c.correction(u, DT)
    f = c.flux(u)
    scale = 2.0 * (DT / H) * float(jnp.sum(jnp.abs(f)))  # summed magnitude of the cancelling terms
    assert_roundoff(float(jnp.sum(corr)), scale=scale, n_ops=N + 2, dtype="float64", label=f"closures.zero_sum.{key}")


@pytest.mark.parametrize("shift", [1, 7])
def test_correction_shift_equivariance(shift):
    """Circular convolutions and the periodic flux difference commute with cyclic shifts of the grid."""
    c = _closure(4, out_scale=1.0)
    u = _u(2, n=32)
    lhs = c.correction(jnp.roll(u, shift), DT)
    rhs = jnp.roll(c.correction(u, DT), shift)
    assert_array_roundoff(lhs, rhs, n_ops=CLOSURE_OPS, dtype="float64", label=f"closures.shift.{shift}")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_closure_dtype_jit_vmap(dtype):
    """Dtype contract (float32 stays float32), jit equals eager, vmap over a batch equals the per-item loop."""
    c = _closure(5, out_scale=1.0)
    ub = jnp.stack([_u(k, dtype=dtype) for k in range(3)])
    eager = c.correction(ub[0], DT)
    jitted = eqx.filter_jit(lambda m, u: m.correction(u, DT))(c, ub[0])
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert c.flux(ub[0]).dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=CLOSURE_OPS, dtype=dtype, label="closures.jit")
    batch = jax.vmap(lambda u: c.correction(u, DT))(ub)
    assert batch.shape == (3, N)
    for b in range(3):
        assert_array_roundoff(batch[b], c.correction(ub[b], DT), n_ops=CLOSURE_OPS, dtype=dtype, label="closures.vmap")


def test_closure_check_grads():
    """The closure is smooth (tanh) in its input and weights: check_grads order 1, forward and reverse (float64)."""
    c = _closure(6, out_scale=1.0, n_channels=3)

    def f(u, w1, w2):
        m = eqx.tree_at(lambda m: (m.conv1.weight, m.conv2.weight), c, (jnp.asarray(w1), jnp.asarray(w2)))
        return m.correction(jnp.asarray(u), DT)

    check_grads(f, (_u(), c.conv1.weight, c.conv2.weight), order=1, modes=("fwd", "rev"))


def test_closure_no_retracing():
    """Repeated jitted corrections with the same shapes reuse one trace (eqx.debug.assert_max_traces)."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(m, u):
        return m.correction(u, DT)

    c = _closure()
    y1 = run(c, _u(1))
    y2 = run(c, _u(2))
    assert not bool(jnp.array_equal(y1, y2))


# ---------------------------------------------------------------- CorrectedStepper


def _base_trajectory(u0, n_steps: int, dt: float = DT):
    """Python loop of eager SSPRK3 steps on the 16-cell coarse model (states (n, 1))."""
    model, base = _coarse(), SSPRK3()
    out = [u0]
    s = u0
    for k in range(n_steps):
        s, _ = base.step(model, s, None, k * dt, dt, PARAMS)
        out.append(s)
    return jnp.stack(out)


def test_corrected_step_composition():
    """CorrectedStepper.step is the base step followed by the closure correction of its output."""
    model, base, c = _coarse(), SSPRK3(), _closure(7, out_scale=1.0)
    st = CorrectedStepper(base, c)
    s = _u()[:, None]
    assert CorrectedStepper.order == 1
    assert st.init(model, s, 0.0, DT, PARAMS) is None
    s1, ss1 = st.step(model, s, None, 0.0, DT, PARAMS)
    b1, _ = base.step(model, s, None, 0.0, DT, PARAMS)
    assert ss1 is None
    assert s1.shape == (N, 1)
    ref = b1 + c.correction(b1[:, 0], DT)[:, None]
    ops = model.ops_per_step() + CLOSURE_OPS
    assert_array_roundoff(s1, ref, n_ops=ops, dtype="float64", label="closures.stepper_compose")


def test_corrected_step_zero_closure_is_base():
    """A closure with zero output layer gives F = 0, so the corrected step equals the base step exactly."""
    model, base = _coarse(), SSPRK3()
    st = CorrectedStepper(base, _zero_closure())
    s = _u(3)[:, None]
    s1, _ = st.step(model, s, None, 0.0, DT, PARAMS)
    b1, _ = base.step(model, s, None, 0.0, DT, PARAMS)
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(b1))


def test_corrected_rollout_conserves_mass():
    """Flux form of base scheme and closure: the cell mean is constant over a 32-step rollout (round-off)."""
    model, st = _coarse(), CorrectedStepper(SSPRK3(), _closure(8, out_scale=1.0))
    s0 = _u(4)[:, None]
    s = s0
    drift = 0.0
    for _ in range(4):
        s = Unrolled().rollout(model, st, s, t0=0.0, dt=DT, n_steps=8, params=PARAMS)
        drift = max(drift, abs(float(jnp.mean(s) - jnp.mean(s0))))
    ops = 32 * (model.ops_per_step() + CLOSURE_OPS + 4) * N
    scale = float(jnp.max(jnp.abs(s0)))
    assert_roundoff(drift, scale=scale, n_ops=ops, dtype="float64", label="closures.rollout_mass")


# ---------------------------------------------------------------- smooth_periodic_ic and fluctuation_energy


def _ic_coefficients(key):
    a = 0.1 * jax.random.normal(key, (3,))
    phi = 2.0 * jnp.pi * jax.random.uniform(jax.random.fold_in(key, 1), (3,))
    return np.asarray(a), np.asarray(phi)


def _ic_scale(key, n: int) -> float:
    """Return the summed magnitude of the cancelling antiderivative differences: 1 + n sum_k 2 |a_k| / (2 pi k)."""
    a, _ = _ic_coefficients(key)
    return 1.0 + n * float(sum(2.0 * abs(a[k]) / (2.0 * math.pi * (k + 1)) for k in range(3)))


def test_ic_matches_gauss_quadrature():
    """Exact cell averages of 0.5 + sum_k a_k sin(2 pi k x + phi_k), against 8-point Gauss-Legendre per cell."""
    key = jax.random.key(10)
    a, phi = _ic_coefficients(key)
    xg, wg = np.polynomial.legendre.leggauss(8)
    edges = np.arange(N + 1) / N
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 / N
    x = mid[:, None] + half * xg[None, :]
    f = 0.5 + sum(a[k] * np.sin(2 * np.pi * (k + 1) * x + phi[k]) for k in range(3))
    ref = 0.5 * (f * wg).sum(axis=1)  # cell average = (1 / h) (h / 2) sum w f
    u = smooth_periodic_ic(key, N)
    assert u.shape == (N, 1)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(u[:, 0]) - ref))),
        scale=_ic_scale(key, N),
        n_ops=32,
        dtype="float64",
        label="closures.ic_quadrature",
    )


def test_ic_restriction_and_mean():
    """Cell averages are exact: the mean of 4 fine cells is the coarse average, and the domain mean is 0.5."""
    key = jax.random.key(11)
    fine = smooth_periodic_ic(key, 4 * N)[:, 0]
    coarse = smooth_periodic_ic(key, N)[:, 0]
    restricted = jnp.mean(fine.reshape(N, 4), axis=1)
    assert_roundoff(
        float(jnp.max(jnp.abs(restricted - coarse))),
        scale=_ic_scale(key, 4 * N),
        n_ops=32,
        dtype="float64",
        label="closures.ic_restriction",
    )
    assert_roundoff(
        float(jnp.mean(coarse)) - 0.5, scale=_ic_scale(key, N), n_ops=2 * N, dtype="float64", label="closures.ic_mean"
    )


def test_ic_jit_vmap_no_retracing():
    """smooth_periodic_ic under jit equals eager, vmaps over keys and does not retrace for a new key."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(k):
        return smooth_periodic_ic(k, N)

    keys = jax.random.split(jax.random.key(12), 3)
    batch = jax.vmap(lambda k: smooth_periodic_ic(k, N))(keys)
    assert batch.shape == (3, N, 1)
    for b in range(3):
        eager = smooth_periodic_ic(keys[b], N)
        assert eager.dtype == jnp.float64
        assert_array_roundoff(run(keys[b]), eager, n_ops=32, dtype="float64", label="closures.ic_jit")
        assert_array_roundoff(batch[b], eager, n_ops=32, dtype="float64", label="closures.ic_vmap")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_fluctuation_energy_hand_and_dtype(dtype):
    """E(u) = h sum_i (u_i - mean u)^2: u = (1, 2, 3, 4), h = 1/4 gives (1/4) 5 = 1.25; dtype kept, jit = eager."""
    u = jnp.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=dtype)
    e = fluctuation_energy(u, 0.25)
    assert e.shape == ()
    assert e.dtype == dtype
    assert_roundoff(float(e) - 1.25, scale=1.25, n_ops=12, dtype=dtype, label="closures.energy_hand")
    jitted = eqx.filter_jit(lambda v: fluctuation_energy(v, 0.25))(u)
    assert_roundoff(float(jitted - e), scale=1.25, n_ops=12, dtype=dtype, label="closures.energy_jit")
    ub = jnp.stack([u, 2.0 * u])
    batch = jax.vmap(lambda v: fluctuation_energy(v, 0.25))(ub)
    assert batch.shape == (2,)
    assert_roundoff(float(batch[1]) - 5.0, scale=5.0, n_ops=12, dtype=dtype, label="closures.energy_vmap")


def test_fluctuation_energy_check_grads():
    """E is a quadratic form in u (gradient 2 h (u - mean u)): check_grads order 1, forward and reverse."""
    check_grads(lambda u: fluctuation_energy(jnp.asarray(u), H), (_u()[:, None],), order=1, modes=("fwd", "rev"))


# ---------------------------------------------------------------- coarse_trajectories


def test_coarse_trajectories_against_loop():
    """Fine SSPRK3 rollout restricted by cell means every `ratio` steps, against a Python loop of steps."""
    n_c, ratio, n_steps = 8, 4, 3
    fine = make_model(BurgersRusanovPC, n=n_c * ratio, boundary="periodic")
    keys = [jax.random.key(10), jax.random.key(11)]
    dt_c = 0.25 / n_c
    data = coarse_trajectories(fine, keys, n_coarse=n_c, ratio=ratio, dt_coarse=dt_c, n_steps=n_steps)
    assert data.shape == (2, n_steps + 1, n_c)
    dt_f = dt_c / ratio
    ops = n_steps * ratio * fine.ops_per_step()
    for b, key in enumerate(keys):
        s = smooth_periodic_ic(key, n_c * ratio)
        snaps = [jnp.mean(s[:, 0].reshape(n_c, ratio), axis=1)]
        for k in range(n_steps * ratio):
            s, _ = SSPRK3().step(fine, s, None, k * dt_f, dt_f, PARAMS)
            if (k + 1) % ratio == 0:
                snaps.append(jnp.mean(s[:, 0].reshape(n_c, ratio), axis=1))
        assert_array_roundoff(data[b], jnp.stack(snaps), n_ops=ops, dtype="float64", label="closures.traj_loop")
        coarse_ic = smooth_periodic_ic(key, n_c)[:, 0]
        assert_array_roundoff(data[b, 0], coarse_ic, n_ops=32, dtype="float64", label="closures.traj_ic")
        drift = float(jnp.max(jnp.abs(jnp.mean(data[b], axis=1) - jnp.mean(data[b, 0]))))
        scale = float(jnp.max(jnp.abs(data[b, 0])))
        assert_roundoff(drift, scale=scale, n_ops=ops * n_c, dtype="float64", label="closures.traj_mass")


# ---------------------------------------------------------------- solver_in_loop_loss


@pytest.mark.parametrize(("stride", "expected"), [(2, 0.5), (1, 2.0 / 3.0)])
def test_loss_hand_case(stride, expected):
    """Windowed squared error: a 0.1 offset on snapshot 3 of an exact trajectory gives c^2 (hits / windows).

    T = 5, unroll = 2: stride 2 has windows s0 = 0, 2 (snapshot 3 hit once, loss c^2 / 2); stride 1 has
    s0 = 0, 1, 2 (hit twice, loss 2 c^2 / 3). Snapshot 3 is never a window start, and the closure is zero.
    """
    c_off = 0.1
    traj = _base_trajectory(_u(5)[:, None], 4)[:, :, 0]
    data = traj[None].at[0, 3].add(c_off)
    st = CorrectedStepper(SSPRK3(), _zero_closure())
    loss = solver_in_loop_loss(st, _coarse(), data, dt=DT, unroll=2, stride=stride)
    assert loss.shape == ()
    scale = 2.0 * c_off * float(jnp.max(jnp.abs(traj))) + expected * c_off**2
    assert_roundoff(
        float(loss) - expected * c_off**2,
        scale=scale,
        n_ops=2 * _coarse().ops_per_step(),
        dtype="float64",
        label=f"closures.loss_hand.{stride}",
    )


def _taylor_data():
    fine = make_model(BurgersRusanovPC, n=4 * N, boundary="periodic")
    keys = [jax.random.key(10), jax.random.key(11)]
    return coarse_trajectories(fine, keys, n_coarse=N, ratio=4, dt_coarse=DT, n_steps=6)


def test_loss_jit_and_no_retracing():
    """The jitted loss equals the eager loss and does not retrace for a new closure of the same structure."""
    data = _taylor_data()
    model = _coarse()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(c):
        return solver_in_loop_loss(CorrectedStepper(SSPRK3(), c), model, data, dt=DT, unroll=2, stride=2)

    c0, c1 = _closure(0), _closure(1)
    eager = solver_in_loop_loss(CorrectedStepper(SSPRK3(), c0), model, data, dt=DT, unroll=2, stride=2)
    j0 = run(c0)
    j1 = run(c1)
    assert not bool(jnp.array_equal(j0, j1))
    ops = 4 * (model.ops_per_step() + CLOSURE_OPS) * N
    assert_roundoff(float(j0 - eager), scale=float(eager), n_ops=ops, dtype="float64", label="closures.loss_jit")


def test_loss_taylor_in_closure_parameters():
    """Taylor test of the solver-in-the-loop loss in the closure parameters (16 cells, unroll 2): slopes 1 and 2.

    The gradient is reverse mode through the corrected SSPRK3 rollouts (Unrolled policy over integrate).
    """
    data = _taylor_data()
    model = _coarse()
    c0 = _closure(0)
    diff, static = eqx.partition(c0, eqx.is_inexact_array)
    x0, unravel = ravel_pytree(diff)

    @jax.jit
    def j(x):
        c = eqx.combine(unravel(x), static)
        return solver_in_loop_loss(CorrectedStepper(SSPRK3(), c), model, data, dt=DT, unroll=2, stride=2)

    g = jax.jit(jax.grad(j))(x0)
    d = jax.random.normal(jax.random.key(42), x0.shape, x0.dtype)
    dj = float(jnp.vdot(g, d))
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label="closures.loss_taylor")


# ---------------------------------------------------------------- train_solver_in_loop


def test_train_solver_in_loop_decreases_loss():
    """Adam on the solver-in-the-loop loss: the history starts at the initial loss and its last value is lower."""
    data = _taylor_data()
    model, base, c0 = _coarse(), SSPRK3(), _closure(0)
    trained, hist = train_solver_in_loop(model, base, c0, data, dt=DT, unroll=2, stride=2, n_steps=20)
    assert isinstance(trained, FluxClosure)
    assert trained.h == c0.h
    assert hist.shape == (20,)
    j0 = solver_in_loop_loss(CorrectedStepper(base, c0), model, data, dt=DT, unroll=2, stride=2)
    ops = 4 * (model.ops_per_step() + CLOSURE_OPS) * N
    assert_roundoff(float(hist[0] - j0), scale=float(j0), n_ops=ops, dtype="float64", label="closures.train_start")
    j_end = solver_in_loop_loss(CorrectedStepper(base, trained), model, data, dt=DT, unroll=2, stride=2)
    assert_positive([float(hist[0] - j_end)], scale=float(hist[0]), label="closures.train_decrease")


# ---------------------------------------------------------------- invalid configuration

_K = jax.random.key(0)


def _fine32():
    return make_model(BurgersRusanovPC, n=32, boundary="periodic")


def _traj(**kw):
    args = {"n_coarse": 8, "ratio": 4, "dt_coarse": 0.01, "n_steps": 2} | kw
    return coarse_trajectories(_fine32(), [_K], **args)


def _loss(data=None, **kw):
    args = {"dt": DT, "unroll": 2, "stride": 1} | kw
    d = jnp.zeros((1, 5, N)) if data is None else data
    return solver_in_loop_loss(CorrectedStepper(SSPRK3(), _closure()), _coarse(), d, **args)


def _train(**kw):
    args = {"dt": DT, "unroll": 2, "stride": 1, "n_steps": 2} | kw
    return train_solver_in_loop(_coarse(), SSPRK3(), _closure(), jnp.zeros((1, 5, N)), **args)


def _bad_state():
    st = CorrectedStepper(SSPRK3(), _closure())
    # The jaxtyping hook rejects a (n, 2) state first; the ValueError is checked on the unwrapped method.
    return inspect.unwrap(CorrectedStepper.step)(st, _coarse(), jnp.zeros((N, 2)), None, 0.0, DT, PARAMS)


INVALID = {
    "closure_h_zero": (lambda: FluxClosure(4, 5, 0.0, key=_K), "h"),
    "closure_channels_zero": (lambda: FluxClosure(0, 5, H, key=_K), "n_channels"),
    "closure_kernel_even": (lambda: FluxClosure(4, 4, H, key=_K), "kernel"),
    "ic_n_zero": (lambda: smooth_periodic_ic(_K, 0), "n"),
    "energy_h_zero": (lambda: fluctuation_energy(jnp.ones((4, 1)), 0.0), "h"),
    "traj_n_coarse_zero": (lambda: _traj(n_coarse=0), "n_coarse"),
    "traj_ratio_zero": (lambda: _traj(ratio=0), "ratio"),
    "traj_dt_zero": (lambda: _traj(dt_coarse=0.0), "dt_coarse"),
    "traj_n_steps_zero": (lambda: _traj(n_steps=0), "n_steps"),
    "traj_no_keys": (
        lambda: coarse_trajectories(_fine32(), [], n_coarse=8, ratio=4, dt_coarse=0.01, n_steps=2),
        "keys",
    ),
    "loss_unroll_zero": (lambda: _loss(unroll=0), "unroll"),
    "loss_stride_zero": (lambda: _loss(stride=0), "stride"),
    "loss_t_le_unroll": (lambda: _loss(data=jnp.zeros((1, 2, N))), "unroll"),
    "train_unroll_zero": (lambda: _train(unroll=0), "unroll"),
    "train_n_steps_zero": (lambda: _train(n_steps=0), "n_steps"),
    "stepper_state_not_n1": (_bad_state, "state"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.11 (unroll, stride >= 1, T > unroll, (n, 1) states, h > 0, sizes >= 1)."""
    make, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()

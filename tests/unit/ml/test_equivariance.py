"""P12-C06: discretization invariance and shift equivariance of the periodic learned layers (section 8).

Laws: sampling commutes with pointwise maps, and a spectral convolution of an input band-limited below
``modes <= n / 2`` is exact on any grid with ``n >= 2 modes``; FFT, pointwise maps and circular convolutions commute
with cyclic shifts; a graph network with relative edge features commutes with relabellings that preserve the edge set.
Every expected value is derived in the test (no reference key).

Measured runtime (loaded laptop, step 17): see the commit message.
"""

import json
import math
import os
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.ml.closures import FluxClosure
from cfdlab.ml.fno import FNO1d
from cfdlab.ml.layers import PeriodicConv1d
from cfdlab.ml.meshgraphnet import MeshGraphNet
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff

pytestmark = pytest.mark.unit

WIDTH = 16  # FNO1d(1, 16, 8, depth, 1, key(0)), section 8 P12-C06
MODES = 8


def _n_ops(n: int) -> int:
    """Section 8 P12-C06 rounding budget of one Fourier layer: W (W + 5 log2 n + 8) (944 at n = 128)."""
    return int(WIDTH * (WIDTH + 5 * math.log2(n) + 8))


def _band7(n: int) -> jax.Array:
    """Sample u(x) = sin(2 pi x) + 0.5 cos(6 pi x + 0.3) + 0.2 sin(14 pi x) (band 7) at x_i = i / n, shape (1, n)."""
    x = jnp.arange(n, dtype=jnp.float64) / n
    u = jnp.sin(2 * jnp.pi * x) + 0.5 * jnp.cos(6 * jnp.pi * x + 0.3) + 0.2 * jnp.sin(14 * jnp.pi * x)
    return u[None, :]


def _fno(depth: int, positional: bool = False) -> FNO1d:
    return FNO1d(1, WIDTH, MODES, depth, 1, key=jax.random.key(0), positional=positional)


def _log_diagnostic(record: dict[str, object]) -> None:
    """Append one unasserted diagnostic record to the metrics log used by cfdlab.testing.tolerances."""
    path = pathlib.Path(os.environ.get("CFDLAB_METRICS", "artifacts/test_metrics.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    test = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"test": test, "time": time.time(), "kind": "diagnostic", **record}, default=float) + "\n")


# ---------------------------------------------------------------- discretization invariance


@pytest.mark.slow  # measured 63 s loaded (step 17, first compile)
def test_fno_depth1_resolution_invariance():
    """One Fourier layer is discretization invariant: f_128[::2] equals f_64 at round-off (band 7 < modes 8)."""
    fno = _fno(1)
    f64, f128 = fno(_band7(64)), fno(_band7(128))
    assert_array_roundoff(f128[:, ::2], f64, n_ops=_n_ops(128), dtype="float64", label="equivariance.fno.d1.64_128")


@pytest.mark.slow  # measured 66 s and 13 s loaded (step 17)
@pytest.mark.parametrize("ratio", [2, 4])
def test_fno_depth4_resolution_invariance(ratio):
    """Four Fourier layers are discretization invariant from n = 128 on: f_{128 r}[::r] equals f_128 at round-off."""
    fno = _fno(4)
    fc, ff = fno(_band7(128)), fno(_band7(128 * ratio))
    n_ops = 4 * _n_ops(128 * ratio)
    assert_array_roundoff(ff[:, ::ratio], fc, n_ops=n_ops, dtype="float64", label=f"equivariance.fno.d4.128_x{ratio}")


def test_fno_depth4_aliasing_diagnostic():
    """Diagnostic (not asserted, ruling 17.3): GELU harmonics above the 64-point Nyquist alias at depth 4."""
    fno = _fno(4)
    f64, f128 = np.asarray(fno(_band7(64))), np.asarray(fno(_band7(128)))
    err = float(np.max(np.abs(f128[:, ::2] - f64)))
    scale = float(np.max(np.abs(f64)))
    _log_diagnostic({"label": "equivariance.fno.d4.64_128", "abs": err, "ref_abs": scale, "rel": err / scale})
    assert np.isfinite(err)


# ---------------------------------------------------------------- shift equivariance


@pytest.mark.parametrize("shift", [1, 5, 17])
def test_fno_shift_equivariance(shift):
    """FFT, pointwise maps and spectral convolution commute with cyclic shifts: f(roll(u, s)) = roll(f(u), s)."""
    fno, u = _fno(4), _band7(64)
    lhs = fno(jnp.roll(u, shift, axis=-1))
    rhs = jnp.roll(fno(u), shift, axis=-1)
    assert_array_roundoff(lhs, rhs, n_ops=4 * _n_ops(64), dtype="float64", label=f"equivariance.fno.shift.{shift}")


def test_fno_positional_breaks_shift_equivariance():
    """Negative control: the positional channel sin(2 pi i / n) breaks shift equivariance (measured 7.8e-2)."""
    fno, u = _fno(4, positional=True), _band7(64)
    lhs = fno(jnp.roll(u, 5, axis=-1))
    rhs = jnp.roll(fno(u), 5, axis=-1)
    with pytest.raises(ToleranceError):
        assert_array_roundoff(lhs, rhs, n_ops=4 * _n_ops(64), dtype="float64", label="equivariance.fno.positional")


def _conv_stack(key: jax.Array) -> tuple[PeriodicConv1d, ...]:
    """Periodic CNN 1 -> 8 -> 8 -> 1 with kernels (5, 3, 5) and tanh between layers."""
    k1, k2, k3 = jax.random.split(key, 3)
    return (
        PeriodicConv1d(1, 8, 5, key=k1),
        PeriodicConv1d(8, 8, 3, key=k2),
        PeriodicConv1d(8, 1, 5, key=k3),
    )


def _apply_stack(stack: tuple[PeriodicConv1d, ...], u: jax.Array) -> jax.Array:
    v = u
    for i, conv in enumerate(stack):
        v = conv(v)
        if i < len(stack) - 1:
            v = jnp.tanh(v)
    return v


# Rounding budgets: sum over layers of the dot-product length c_in k plus one activation per layer, rounded up.
STACK_OPS = 128  # 5 + 24 + 40 + 3
CLOSURE_OPS = 128  # conv1 5 + conv2 16 x 5 + tanh + flux difference and dt / h scaling


@pytest.mark.parametrize("shift", [pytest.param(1, marks=pytest.mark.slow), 7])  # shift 1 >10 s loaded
def test_flux_closure_shift_equivariance(shift):
    """The flux-form closure C(u) = -(dt / h)(F_{i+1/2} - F_{i-1/2}) commutes with cyclic shifts (n = 32)."""
    closure = FluxClosure(16, 5, 1.0 / 32, key=jax.random.key(0))
    u = _band7(32)[0]
    dt = jnp.asarray(0.25 / 32, dtype=jnp.float64)
    lhs = closure.correction(jnp.roll(u, shift), dt)
    rhs = jnp.roll(closure.correction(u, dt), shift)
    assert_array_roundoff(lhs, rhs, n_ops=CLOSURE_OPS, dtype="float64", label=f"equivariance.closure.shift.{shift}")


@pytest.mark.parametrize("shift", [pytest.param(1, marks=pytest.mark.slow), 7])  # shift 1 >10 s loaded
def test_periodic_conv_stack_shift_equivariance(shift):
    """A stack of circular convolutions and pointwise tanh commutes with cyclic shifts (n = 32)."""
    stack = _conv_stack(jax.random.key(0))
    u = _band7(32)
    lhs = _apply_stack(stack, jnp.roll(u, shift, axis=-1))
    rhs = jnp.roll(_apply_stack(stack, u), shift, axis=-1)
    assert_array_roundoff(lhs, rhs, n_ops=STACK_OPS, dtype="float64", label=f"equivariance.convstack.shift.{shift}")


# ---------------------------------------------------------------- graph relabelling

MGN_WIDTH = 16
# "2 x MLP ops + degree": MLP ops are the summed fan-ins of every MLP layer on the forward path, node and edge
# encoders 2 (1 + 16 + 16), per message step edge (48 + 16 + 16) and node (32 + 16 + 16), decoder 3 x 16 = 402;
# the ring has in-degree 2.
MGN_OPS = 2 * (2 * 33 + 2 * (80 + 64) + 48) + 2


def _ring(n: int = 32) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Ring graph with edges i -> i +- 1 and periodic relative coordinates x_j - x_i as edge features."""
    i = np.arange(n)
    senders = np.concatenate([(i + 1) % n, (i - 1) % n])
    receivers = np.concatenate([i, i])
    dx = np.concatenate([np.full(n, 1.0 / n), np.full(n, -1.0 / n)])
    return jnp.asarray(senders, dtype=jnp.int32), jnp.asarray(receivers, dtype=jnp.int32), jnp.asarray(dx[:, None])


@pytest.mark.parametrize("shift", [pytest.param(1, marks=pytest.mark.slow), 7])  # shift 1 >10 s loaded
def test_meshgraphnet_ring_relabelling(shift):
    """Relabelling i -> i + s mod 32 maps the ring's edge set onto itself, so f(roll(x, s)) = roll(f(x), s)."""
    net = MeshGraphNet(1, 1, MGN_WIDTH, 2, 1, key=jax.random.key(0))
    senders, receivers, edges = _ring()
    nodes = _band7(32).T
    lhs = net(jnp.roll(nodes, shift, axis=0), senders, receivers, edges)
    rhs = jnp.roll(net(nodes, senders, receivers, edges), shift, axis=0)
    assert_array_roundoff(lhs, rhs, n_ops=MGN_OPS, dtype="float64", label=f"equivariance.mgn.shift.{shift}")

"""shard_map + ppermute halo exchange: the gradient equals the single-device gradient on 4 host devices (P13-C03).

Law: for the periodic heat equation u_t = nu u_xx, explicit Euler with the 3-point stencil, the discrete map
u0 -> u_n is the same linear map whether the periodic ring is one array (``jnp.roll``) or four shards exchanging
one-cell halos with ``lax.ppermute``; reverse mode transposes each ppermute into the opposite ppermute, so the
gradient of J = 0.5 sum u_n^2 must agree to round-off (no reference key).

XLA reads ``--xla_force_host_platform_device_count`` when the backend initializes, so the sharded run happens in a
subprocess with the flag set before ``import jax``; the parent compares the printed gradients.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from cfdlab.testing.tolerances import assert_roundoff

pytestmark = pytest.mark.ad

N_DEV = 4
N_CELLS = 64
N_STEPS = 50
R = 0.2  # nu dt / h^2, below the 0.5 stability limit

SCRIPT = """
import json, sys
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from cfdlab.benchmarks import distributed as D

assert jax.device_count() == {n_dev}, jax.device_count()
u0 = np.sin(2 * np.pi * (np.arange({n}) + 0.5) / {n}) + 0.3 * np.cos(6 * np.pi * (np.arange({n}) + 0.5) / {n})
mesh = D.make_mesh({n_dev})
g_sharded = jax.grad(D.sharded_objective, argnums=0)(u0, {r}, {steps}, mesh)
g_single = jax.grad(D.single_objective, argnums=0)(u0, {r}, {steps})
print(json.dumps({{"devices": jax.device_count(), "sharded": np.asarray(g_sharded).tolist(),
                   "single": np.asarray(g_single).tolist()}}))
"""


def _run() -> dict[str, object]:
    env = dict(os.environ)
    env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={N_DEV}"
    env["JAX_PLATFORMS"] = "cpu"
    code = SCRIPT.format(n_dev=N_DEV, n=N_CELLS, r=R, steps=N_STEPS)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False, timeout=280)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_sharded_gradient_equals_single_device_gradient() -> None:
    """Gradient of the periodic-heat objective through shard_map + ppermute equals the single-device gradient.

    Law as in the module docstring. ``assert_roundoff(max |g_sharded - g_single|, scale = max |g_single|,
    n_ops = 10 x n_steps, float64)``: each step is about 5 flops forward and 5 in the transposed sweep.
    """
    out = _run()
    assert out["devices"] == N_DEV
    gs = np.asarray(out["sharded"], dtype=np.float64)
    g1 = np.asarray(out["single"], dtype=np.float64)
    assert gs.shape == g1.shape == (N_CELLS,)
    scale = float(np.max(np.abs(g1)))
    assert scale > 0.1  # the gradient is not trivially zero
    assert_roundoff(
        float(np.max(np.abs(gs - g1))), scale=scale, n_ops=10 * N_STEPS, dtype=np.float64, label="shard_map_grad"
    )


def test_single_device_gradient_matches_closed_form() -> None:
    """The reference gradient is right: for J = 0.5 |A^n u0|^2 with symmetric A, grad J = A^(2n) u0 (no ref key)."""
    code = f"""
import json
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from cfdlab.benchmarks import distributed as D
n, r, steps = {N_CELLS}, {R}, {N_STEPS}
u0 = np.sin(2 * np.pi * (np.arange(n) + 0.5) / n)
g = np.asarray(jax.grad(D.single_objective)(u0, r, steps))
A = (1 - 2 * r) * np.eye(n) + r * (np.roll(np.eye(n), 1, 0) + np.roll(np.eye(n), -1, 0))
ref = np.linalg.matrix_power(A, 2 * steps) @ u0
print(json.dumps({{"err": float(np.max(np.abs(g - ref))), "scale": float(np.max(np.abs(ref)))}}))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=280)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert_roundoff(out["err"], scale=out["scale"], n_ops=10 * N_STEPS, dtype=np.float64, label="heat_closed_form")

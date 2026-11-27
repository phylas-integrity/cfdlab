"""P11-C03: compiled reverse-mode memory of the checkpoint policies (contract docs/design/phase-11.md section 8).

Law: rematerialization changes memory, not values (Griewank and Walther 2000). Problem: the Phase 00 probe,
``CubicDecay`` (``du/dt = -k u^3``, ``k = 1``), ``RK4``, 2000 float64 unknowns (one state is 16000 bytes),
``u0 = 1 + 0.5 sin(linspace(0, 6, 2000))``, ``dt = 1e-3``, ``J(u0) = sum(u_T^2)``. Memory is
``reverse_temp_bytes(J, u0)`` in bytes; ``states = bytes / 16000``.

Memory assertions are integer arithmetic on bytes against the memory model ``stored_states`` of each policy (no
tolerance, no literal ratio): ``TwoLevel`` and ``Recursive`` lie in the band
``stored_states(n) <= states <= stored_states(n) + 1``; ``Unrolled`` satisfies ``states >= stored_states(n) = n``
and the linear growth ``states(4n) - states(n) >= stored_states(4n) - stored_states(n) = 3n``. Every measurement
is appended as one JSON line to ``artifacts/checkpoint_memory.jsonl`` (gitignored) and printed.

References
----------
- A. Griewank, A. Walther, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.
"""

import json
import math
import pathlib
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.adjoint.checkpoint import (
    AbstractCheckpointPolicy,
    Recursive,
    Unrolled,
    balanced_two_level,
    reverse_temp_bytes,
)
from cfdlab.adjoint.realview import flatten_real
from cfdlab.adjoint.taylor import case_rollout
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.fixtures import RK4, CubicDecay
from cfdlab.testing.tolerances import assert_array_roundoff

pytestmark = pytest.mark.ad

N_UNKNOWNS = 2000
STATE_BYTES = 8 * N_UNKNOWNS  # one float64 state
PARAMS = {"k": jnp.asarray(1.0)}
DT = 1e-3
OPS = CubicDecay().ops_per_step()  # 32
LOG = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "checkpoint_memory.jsonl"
# Amendment 13: the memory claim is asserted on nonlinear rows whose reverse pass stores state-sized residuals;
# the linear dg2d row is a logged, explained measurement.
NONLINEAR_KEYS = ["spectral.burgers1d", "spectral.ins2d.vorticity"]
LINEAR_KEY = "dg2d.advection.upwind.p2.ssprk3"
REGISTRY_KEYS = [*NONLINEAR_KEYS, LINEAR_KEY]

# (label, policy, n_steps) of section 8 P11-C03; test ids are "label-n".
CASES: list[tuple[str, AbstractCheckpointPolicy, int]] = [
    *[("unrolled", Unrolled(), n) for n in (64, 256, 1024)],
    *[("twolevel", balanced_two_level(n), n) for n in (64, 256, 1024, 4096)],
    ("recursive444", Recursive((4, 4, 4)), 64),
    ("recursive2x6", Recursive((2,) * 6), 64),
    ("recursive4x4", Recursive((4,) * 4), 256),
    ("recursive16x3", Recursive((16,) * 3), 4096),
    ("recursive8x4", Recursive((8,) * 4), 4096),
    ("recursive4x6", Recursive((4,) * 6), 4096),
]
GRAD_CASES = [c for c in CASES if not isinstance(c[1], Unrolled) and c[2] <= 1024]

_MEASURED: dict[tuple[str, int], int] = {}


def _u0() -> jax.Array:
    """Phase 00 probe initial state ``1 + 0.5 sin(linspace(0, 6, 2000))`` in float64."""
    return (1.0 + 0.5 * jnp.sin(jnp.linspace(0.0, 6.0, N_UNKNOWNS))).astype(jnp.float64)


def _objective(policy: AbstractCheckpointPolicy, n_steps: int) -> Callable[[jax.Array], jax.Array]:
    """``J(u0) = sum(u_T^2)`` through ``policy.rollout``."""

    def J(u: jax.Array) -> jax.Array:
        uT = policy.rollout(CubicDecay(), RK4(), u, t0=0.0, dt=DT, n_steps=n_steps, params=PARAMS)
        return jnp.sum(uT**2)

    return J


def _log(record: dict[str, Any]) -> None:
    """Append one JSON line to the gitignored log and print it (the "logged" part of the criterion)."""
    record = {**record, "backend": jax.default_backend(), "jax": jax.__version__}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    print(json.dumps(record))


def _measure(name: str, policy: AbstractCheckpointPolicy, n_steps: int) -> int:
    """Return (and cache, log) the compiled reverse temp bytes of ``J`` under ``policy`` at ``n_steps``."""
    if (name, n_steps) not in _MEASURED:
        nbytes = reverse_temp_bytes(_objective(policy, n_steps), _u0())
        _MEASURED[(name, n_steps)] = nbytes
        _log(
            {
                "policy": name,
                "n_steps": n_steps,
                "states": nbytes / STATE_BYTES,
                "stored_states": policy.stored_states(n_steps),
                "bytes": nbytes,
            }
        )
    return _MEASURED[(name, n_steps)]


def _ids(cases: list[tuple[str, AbstractCheckpointPolicy, int]]) -> list[str]:
    return [f"{label}-{n}" for label, _, n in cases]


@pytest.mark.parametrize(("label", "policy", "n_steps"), CASES, ids=_ids(CASES))
def test_memory_scaling(label: str, policy: AbstractCheckpointPolicy, n_steps: int) -> None:
    """Griewank and Walther 2000: compiled reverse memory follows each policy's memory model ``stored_states``.

    Checkpointing (``TwoLevel``, ``Recursive``): ``stored_states(n) <= states <= stored_states(n) + 1`` in bytes,
    which pins ``n / every + every + 2`` and ``sum(branching) + 2``. ``Unrolled``: ``states >= n`` and, from
    ``n = 256`` on, the linear growth ``states(n) - states(n / 4) >= stored_states(n) - stored_states(n / 4)``.
    """
    nbytes = _measure(label, policy, n_steps)
    stored = policy.stored_states(n_steps)
    if isinstance(policy, Unrolled):
        assert nbytes >= stored * STATE_BYTES, (label, n_steps, nbytes, stored)
        if n_steps >= 256:
            n_prev = n_steps // 4
            prev = _measure(label, policy, n_prev)
            growth = stored - policy.stored_states(n_prev)  # 3 n_prev
            assert nbytes - prev >= growth * STATE_BYTES, (label, n_steps, nbytes - prev, growth * STATE_BYTES)
    else:
        assert stored * STATE_BYTES <= nbytes <= (stored + 1) * STATE_BYTES, (label, n_steps, nbytes, stored)


@pytest.mark.parametrize(("label", "policy", "n_steps"), GRAD_CASES, ids=_ids(GRAD_CASES))
def test_policies_equal_gradient(label: str, policy: AbstractCheckpointPolicy, n_steps: int) -> None:
    """Griewank and Walther 2000: rematerialization changes memory, not values; gradient equals ``Unrolled``'s.

    ``assert_array_roundoff(n_ops = n_steps * 32 * 2)`` (``ops_per_step = 32``, forward plus reverse).
    """
    u0 = _u0()
    g = jax.jit(jax.grad(_objective(policy, n_steps)))(u0)
    g_ref = jax.jit(jax.grad(_objective(Unrolled(), n_steps)))(u0)
    assert_array_roundoff(g, g_ref, n_ops=n_steps * OPS * 2, dtype=u0.dtype, label=f"P11-C03 grad {label}-{n_steps}")


def _registry_objective(case: Any, flag: bool) -> tuple[Callable[[jax.Array], jax.Array], jax.Array]:
    """P11-C01 objective ``J(x) = mean(Phi(x)^2) + <c, Phi(x)>``, ``c = normal(key(5)) / sqrt(M)``."""
    phi, x0 = case_rollout(case, flag)
    m = jax.eval_shape(phi, x0).shape
    c = jax.random.normal(jax.random.key(5), m, x0.dtype) / math.sqrt(math.prod(m))

    def J(x: jax.Array) -> jax.Array:
        y = phi(x)
        return jnp.mean(y**2) + jnp.vdot(c, y)

    return J, x0


def _state_dependent_residuals(case: Any) -> int:
    """Count state-dependent, state-sized residuals of one step's VJP on the real view.

    A residual is a leaf of the ``jax.vjp`` closure of ``x -> R(step(R^{-1}(x)))`` (``R`` the real view) of at
    least half the bytes of one real-view state whose value differs between ``x0`` and ``x0 + d`` (``d`` from
    ``key(0)``). Constant leaves (connectivity, metric terms) do not depend on the state and are not counted.
    """
    x0, unflatten = flatten_real(case.state0)
    ss = case.stepper.init(case.model, case.state0, 0.0, case.dt, case.params)

    def one_step(x: jax.Array) -> jax.Array:
        s, _ = case.stepper.step(case.model, unflatten(x), ss, 0.0, case.dt, case.params)
        return flatten_real(s)[0]

    d = jax.random.normal(jax.random.key(0), x0.shape, x0.dtype)
    leaves_a = jax.tree.leaves(jax.vjp(one_step, x0)[1])
    leaves_b = jax.tree.leaves(jax.vjp(one_step, x0 + d)[1])
    assert len(leaves_a) == len(leaves_b), (len(leaves_a), len(leaves_b))
    state_bytes = x0.size * x0.dtype.itemsize
    return sum(
        1
        for a, b in zip(leaves_a, leaves_b, strict=True)
        if isinstance(a, jax.Array) and 2 * a.size * a.dtype.itemsize >= state_bytes and not jnp.array_equal(a, b)
    )


@pytest.mark.parametrize("key", REGISTRY_KEYS)
def test_step_residuals(key: str) -> None:
    """Reverse mode of a linear map needs no primal residuals (the VJP of ``x -> A x`` is ``w -> A^T w``).

    Amendment 13 mechanism, integer counts: one step of the linear dg2d upwind row keeps no state-dependent,
    state-sized residual; one step of each nonlinear spectral row keeps at least one.
    """
    case = require_ad_mode(registry.get(key), "vjp_unrolled")
    count = _state_dependent_residuals(case)
    print(json.dumps({"key": key, "state_dependent_residuals": count}))
    if key == LINEAR_KEY:
        assert count == 0, (key, count)
    else:
        assert count >= 1, (key, count)


def _registry_memory(key: str) -> tuple[int, int]:
    """Gradient equality (checkpointed vs unrolled) and the logged reverse temp bytes ``(twolevel, unrolled)``."""
    entry = registry.get(key)
    case = require_ad_mode(entry, "vjp_checkpointed")
    require_ad_mode(entry, "vjp_unrolled")
    J_c, x0 = _registry_objective(case, True)
    J_u, _ = _registry_objective(case, False)
    g_c = jax.jit(jax.grad(J_c))(x0)
    g_u = jax.jit(jax.grad(J_u))(x0)
    n_ops = case.n_steps * case.model.ops_per_step() * 2
    assert_array_roundoff(g_c, g_u, n_ops=n_ops, dtype=x0.dtype, label=f"P11-C03 registry {key}")
    bytes_c = reverse_temp_bytes(J_c, x0)
    bytes_u = reverse_temp_bytes(J_u, x0)
    state_bytes = x0.size * x0.dtype.itemsize
    for name, nbytes in (("twolevel", bytes_c), ("unrolled", bytes_u)):
        _log({"policy": f"{key}:{name}", "n_steps": case.n_steps, "states": nbytes / state_bytes, "bytes": nbytes})
    return bytes_c, bytes_u


# spectral.ins2d.vorticity measured 20.5 s (loaded laptop), under 10 s in the idle re-timing 2026-11-24: fast.
NONLINEAR_PARAMS = list(NONLINEAR_KEYS)


@pytest.mark.parametrize("key", NONLINEAR_PARAMS)
def test_checkpointed_equals_plain_registry(key: str) -> None:
    """Griewank and Walther 2000 on nonlinear registry rows: checkpointed gradient equals unrolled, less memory.

    ``case_rollout(case, True)`` against ``case_rollout(case, False)`` by ``assert_array_roundoff(n_ops =
    n_steps * ops_per_step * 2)``; the compiled reverse temp bytes of the checkpointed program are below the
    unrolled program's (section 17 build-time check, amendment 13 rows).
    """
    bytes_c, bytes_u = _registry_memory(key)
    assert bytes_c < bytes_u, (key, bytes_c, bytes_u)


def test_checkpointed_equals_plain_linear_row() -> None:
    """Griewank and Walther 2000 on the linear dg2d upwind row: checkpointed gradient equals unrolled.

    Memory is logged, not compared (amendment 13): the step is linear, so the unrolled reverse pass stores no
    state-dependent residuals (``test_step_residuals``) and checkpointing only adds carries (measured 14.74
    against 13.72 states on jax 0.12.0.1 CPU).
    """
    bytes_c, bytes_u = _registry_memory(LINEAR_KEY)
    print(json.dumps({"key": LINEAR_KEY, "twolevel_bytes": bytes_c, "unrolled_bytes": bytes_u}))

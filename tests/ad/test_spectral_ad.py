"""AD tier for the five spectral registry rows: jvp, unrolled and checkpointed reverse mode (contract section 6).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``u0`` along ``du``,
``r0(h) = |J(u0 + h du) - J(u0)| = O(h)`` and ``r1(h) = |J(u0 + h du) - J(u0) - h dJ| = O(h^2)``
(``assert_taylor_slopes``, ``hs = h0 2^-k``, ``k = 0..4``, ``du`` from ``jax.random.key(0)``; ``h0 = 1e-3``,
``1e-4`` for the 3D row, with the precondition ``h0 |dJ| / r1(h0) >= 10`` asserted per row, amendment 9).
Rematerialization changes memory, not values (Griewank and Walther 2000): the checkpointed gradient
equals the unrolled one at round-off. Undeclared modes raise ``ValueError`` (KICKOFF rule).

``J = rollout_objective(case.model, case.stepper, case.dt, n_snapshots, every, case.params, to_state =
rfftn, qoi = mean(irfftn(s)^2), checkpoint_inner = flag)`` from ``u0 = to_physical(case.state0)``, with
``(n_snapshots, every) = (4, n_steps // 4)`` for the 1D and 2D rows and ``(2, 5)`` for the 3D row.
Every test obtains its case through ``require_ad_mode`` (``cfdlab.registry.admodes``) and reaches the
model only through that case. Contract: docs/design/phase-06.md section 6. No reference-registry key is
used (all expected values are derived).

References
----------
- A. Griewank, A. Walther, ACM TOMS 26, 19-45, 2000, doi:10.1145/347837.347846.
- S. M. Cox, P. C. Matthews, J. Comput. Phys. 176, 430-455, 2002, doi:10.1006/jcph.2002.6995.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import Case
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.ad import rollout_objective
from cfdlab.spectral.fourier import to_physical, to_spectral
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_taylor_slopes

pytestmark = pytest.mark.ad

MIN_STEP_RATIO = 10.0  # precondition h0 |dJ| / r1(h0) >= 10: first-order term dominates (amendment 9)
UNDECLARED = ["none", "vjp_implicit"]


def _rows(mode: str) -> list[Any]:
    return list(registry.select(family="spectral", ad_mode=mode))


def _key(entry: Any) -> str:
    return entry.metadata.key


def _schedule(case: Case) -> tuple[int, int]:
    """``(n_snapshots, every)`` of contract section 6: the 3D row uses its first 10 steps."""
    if case.model.grid.ndim == 3:
        return 2, 5
    return 4, case.n_steps // 4


def _steps(case: Case) -> list[float]:
    """``hs = h0 2^-k``, ``k = 0..4``: ``h0 = 1e-4`` for the 3D row, ``1e-3`` otherwise (amendment 9)."""
    h0 = 1e-4 if case.model.grid.ndim == 3 else 1e-3
    return [h0 * 2.0**-k for k in range(5)]


def _objective(case: Case, flag: bool) -> tuple[Callable[[Any], Any], Any]:
    grid = case.model.grid
    n_snapshots, every = _schedule(case)
    j = rollout_objective(
        case.model,
        case.stepper,
        case.dt,
        n_snapshots,
        every,
        case.params,
        to_state=lambda u: to_spectral(u, grid),
        qoi=lambda s: jnp.mean(to_physical(s, grid) ** 2),
        checkpoint_inner=flag,
    )
    return jax.jit(j), to_physical(case.state0, grid)


def _taylor(j: Callable[[Any], Any], u0: Any, du: Any, dj: float, hs: list[float], label: str) -> None:
    j0 = float(j(u0))
    jh = [float(j(u0 + h * du)) for h in hs]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, hs, strict=True)]
    ratio = hs[0] * abs(dj) / r1[0]
    print(f"{label}: J0 {j0:.6f} r1 {r1[0]:.3e} .. {r1[-1]:.3e} h0|dJ|/r1(h0) {ratio:.2f}")
    assert_positive([ratio - MIN_STEP_RATIO], scale=MIN_STEP_RATIO, label=f"{label}:step_ratio")
    assert_taylor_slopes(hs, r0, r1, scale=abs(j0), label=label)


def _direction(u0: Any) -> Any:
    return jax.random.normal(jax.random.key(0), u0.shape, dtype=u0.dtype)


@pytest.mark.parametrize("entry", _rows("jvp"), ids=_key)
def test_jvp_taylor(entry):
    """Forward mode is the true derivative: Taylor remainder slopes 1 and 2 with dJ = jvp(J) (Taylor's theorem)."""
    case = require_ad_mode(entry, "jvp")
    j, u0 = _objective(case, flag=False)
    du = _direction(u0)
    dj = float(jax.jit(lambda u, v: jax.jvp(j, (u,), (v,))[1])(u0, du))
    _taylor(j, u0, du, dj, _steps(case), f"{_key(entry)}:jvp")


@pytest.mark.parametrize("entry", _rows("vjp_unrolled"), ids=_key)
def test_vjp_unrolled_taylor(entry):
    """Unrolled reverse mode is the true gradient: Taylor slopes 1 and 2 with dJ = <grad J, du> (Taylor's theorem)."""
    case = require_ad_mode(entry, "vjp_unrolled")
    j, u0 = _objective(case, flag=False)
    du = _direction(u0)
    dj = float(jnp.vdot(jax.jit(jax.grad(j))(u0), du))
    _taylor(j, u0, du, dj, _steps(case), f"{_key(entry)}:vjp_unrolled")


@pytest.mark.parametrize("entry", _rows("vjp_checkpointed"), ids=_key)
def test_vjp_checkpointed(entry):
    """Checkpointed reverse mode through integrate: Taylor slopes, and equal to the unrolled gradient (Griewank 2000).

    ``assert_array_roundoff(g_ckpt, g_plain, n_ops = n_steps * 4 * ops_per_step)``.
    """
    case = require_ad_mode(entry, "vjp_checkpointed")
    j, u0 = _objective(case, flag=True)
    j_plain, _ = _objective(case, flag=False)
    du = _direction(u0)
    g_ckpt = jax.jit(jax.grad(j))(u0)
    g_plain = jax.jit(jax.grad(j_plain))(u0)
    _taylor(j, u0, du, float(jnp.vdot(g_ckpt, du)), _steps(case), f"{_key(entry)}:vjp_checkpointed")
    n_snapshots, every = _schedule(case)
    assert g_ckpt.shape == u0.shape
    assert_array_roundoff(
        np.asarray(g_ckpt),
        np.asarray(g_plain),
        n_ops=n_snapshots * every * 4 * case.model.ops_per_step(),
        dtype="float64",
        label=f"{_key(entry)}:ckpt_vs_plain",
    )


@pytest.mark.parametrize("mode", UNDECLARED)
@pytest.mark.parametrize("entry", registry.select(family="spectral"), ids=_key)
def test_undeclared_modes_raise(entry, mode):
    """Undeclared AD modes raise a clear ValueError naming the mode (KICKOFF rule; cfdlab.registry.admodes)."""
    with pytest.raises(ValueError, match=mode):
        require_ad_mode(entry, mode)

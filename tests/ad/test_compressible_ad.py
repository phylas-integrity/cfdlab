"""AD tier for the five Phase 04 compressible rows: forward-mode Taylor tests and undeclared modes (section 11).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``u0`` along ``d``,
``r0(h) = |J(u0 + h d) - J(u0)| = O(h)`` and ``r1(h) = |J(u0 + h d) - J(u0) - h dJ| = O(h^2)``. Every row declares
``{"jvp"}`` only (reverse mode is computed but not declared, contract open question Q9), so ``dJ`` comes from
``jax.jvp`` and the test asserts continuity (``r0`` order 1, ``assert_convergence_order``) and
``p1 - p0 >= MIN_REMAINDER_GAP`` (the first-order remainder decays faster than the zeroth: ``jvp`` is the
derivative of the active smooth piece across the limiter kinks), the Phase 03 ``jvp``-only pattern. Before the
fits the step-choice rule ``h0 |dJ| / r1(h0) >= STEP_RATIO_MIN`` is asserted (the first-order term dominates the
remainder at the largest step; the revision-1 slope miss came from violating it). Undeclared modes raise
``ValueError`` (KICKOFF rule).

Every case obtains its ``Case`` from ``require_ad_mode(entry, mode)`` (``cfdlab.registry.admodes``) and reaches
the model only through it: ``case.objective``, the one-SSPRK3-step smoke objective
``J(u0) = (1/N) sum_i w_i rho_i(dt)^2`` (contract section 14.2). Smooth direction (section 11):
``d_c(x) = sum_{m=1..3} a_{cm} sin(2 pi m (x_0 + ... + x_{D-1})) + b_{cm} cos(2 pi m (x_0 - 2 x_{D-1}))``,
``(a, b) = normal(key(0), (2, 3, D + 2))``; ``hs = 1e-4 / 2^k``, ``k = 0..4``. Contract: docs/design/phase-04.md,
sections 11 and 14.2. No reference-registry key is used.

References
----------
- Shu, C.-W. and Osher, S. (1988), Efficient implementation of essentially non-oscillatory shock-capturing
  schemes, Journal of Computational Physics 77, 439-471. doi:10.1016/0021-9991(88)90177-5
- Griewank, A. and Walther, A. (2008), Evaluating Derivatives, 2nd ed., SIAM. doi:10.1137/1.9780898717761
"""

import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.compressible.models import AbstractCompressibleModel
from cfdlab.core.interfaces import Case, SolverEntry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_convergence_order, assert_positive, observed_order

pytestmark = pytest.mark.ad

STEP_RATIO_MIN = 10.0  # named threshold, not a tolerance: rule h0 |dJ| / r1(h0) >= 10 (section 11)
MIN_REMAINDER_GAP = 0.5  # named threshold, not a tolerance: p1 - p0 (smallest prototype gap 0.906)
H0 = 1e-4
HS = [H0 / 2.0**k for k in range(5)]
N_MODES = 3
UNDECLARED = ("vjp_unrolled", "vjp_checkpointed", "vjp_implicit")

ROWS = tuple(e for e in registry.select(family="fv") if ".compressible." in e.metadata.key)
# every Taylor case measured above 10 s (section 11), loaded machine 2026-11-24: 46, 76, 84, 56, 130 s in ROWS order
# (informational under load, amendment 13; re-checked at the idle re-time); the 16 other cases take < 0.1 s each
SLOW_KEYS: frozenset[str] = frozenset(e.metadata.key for e in ROWS)


def _key(entry: SolverEntry) -> str:
    return entry.metadata.key


def _model(case: Case) -> AbstractCompressibleModel:
    model = case.model
    assert isinstance(model, AbstractCompressibleModel)
    return model


def _smooth_direction(case: Case) -> jax.Array:
    """Return the three-mode direction of section 11, shape ``(*n, D + 2)``."""
    u0 = jnp.asarray(case.state0)
    x = _model(case).scheme.grid.coordinates("cell")
    dim = x.shape[-1]
    assert u0.shape[-1] == dim + 2
    ab = jax.random.normal(jax.random.key(0), (2, N_MODES, dim + 2), dtype=u0.dtype)
    m = jnp.arange(1, N_MODES + 1, dtype=u0.dtype)
    s_arg = jnp.sum(x, axis=-1)
    c_arg = x[..., 0] - 2.0 * x[..., dim - 1]
    sin_t = jnp.sin(2.0 * jnp.pi * m * s_arg[..., None])
    cos_t = jnp.cos(2.0 * jnp.pi * m * c_arg[..., None])
    d = sin_t @ ab[0] + cos_t @ ab[1]
    assert d.shape == u0.shape
    return d


def _remainders(j: Callable[[Any], Any], u0: Any, d: Any, dj: float) -> tuple[float, list[float], list[float]]:
    """Return ``J(u0)``, ``r0(h)`` and ``r1(h)`` over ``HS``."""
    j0 = float(j(u0))
    jh = [float(j(u0 + h * d)) for h in HS]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, HS, strict=True)]
    return j0, r0, r1


def _param(entry: SolverEntry) -> Any:
    marks = (pytest.mark.slow,) if _key(entry) in SLOW_KEYS else ()
    return pytest.param(entry, id=_key(entry), marks=marks)


@pytest.mark.parametrize("entry", [_param(e) for e in ROWS])
def test_jvp_taylor_remainders_compressible(entry: SolverEntry) -> None:
    """Taylor remainders with the forward-mode derivative only (Taylor's theorem on the active smooth piece).

    ``dJ = jax.jvp(case.objective, (u0,), (d,))`` (no ``jax.grad``). First the step rule
    ``h0 |dJ| / r1(h0) >= STEP_RATIO_MIN`` (``assert_positive`` on the margin); then continuity
    ``assert_convergence_order(hs, r0, expected = 1, reference_abs = |J(u0)|, n_ops_hint = 1)`` and
    ``p1 - p0 >= MIN_REMAINDER_GAP`` with ``p0, p1`` the ``observed_order`` fits.
    """
    t_start = time.perf_counter()
    case = require_ad_mode(entry, "jvp")
    j = jax.jit(case.objective)
    u0 = jnp.asarray(case.state0)
    d = _smooth_direction(case)
    dj = float(jax.jit(lambda u, v: jax.jvp(case.objective, (u,), (v,))[1])(u0, d))
    j0, r0, r1 = _remainders(j, u0, d, dj)
    ratio = H0 * abs(dj) / r1[0]
    p0, local0 = observed_order(HS, r0)
    p1, local1 = observed_order(HS, r1)
    print(
        f"{_key(entry)}: J0 {j0:.6f} dJ {dj:.4e} ratio {ratio:.2f} p0 {p0:.3f} {local0} p1 {p1:.3f} {local1} "
        f"gap {p1 - p0:.3f} r1min {min(r1):.3e} time {time.perf_counter() - t_start:.1f} s"
    )
    assert_positive([ratio - STEP_RATIO_MIN], scale=STEP_RATIO_MIN, label=f"{_key(entry)}:jvp step_ratio")
    assert_convergence_order(
        HS, r0, expected=1.0, reference_abs=abs(j0), n_ops_hint=1, label=f"{_key(entry)}:jvp r0 continuity"
    )
    assert p1 - p0 >= MIN_REMAINDER_GAP, f"{_key(entry)}: p1 - p0 = {p1 - p0:.3f} < {MIN_REMAINDER_GAP} ({r1})"


UNDECLARED_CASES = [pytest.param(e, mode, id=f"{_key(e)}-{mode}") for e in ROWS for mode in UNDECLARED]


@pytest.mark.parametrize(("entry", "mode"), UNDECLARED_CASES)
def test_undeclared_ad_modes_raise_compressible(entry: SolverEntry, mode: Any) -> None:
    """Undeclared AD modes raise a clear ValueError naming the key (KICKOFF rule; ``require_ad_mode``)."""
    with pytest.raises(ValueError, match=rf"{_key(entry)}.*not declared"):
        require_ad_mode(entry, mode)


def test_row_set_compressible() -> None:
    """Section 11 declaration rule: 5 compressible fv rows, each declaring exactly ``{"jvp"}``; 15 undeclared."""
    assert len(ROWS) == 5
    assert all(e.metadata.ad_modes == frozenset({"jvp"}) for e in ROWS)
    assert len(UNDECLARED_CASES) == 15

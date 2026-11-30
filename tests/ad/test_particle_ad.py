"""AD tier for the particle rows: jvp, unrolled and checkpointed reverse mode, undeclared modes (contract section 6).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``z0`` along ``dz``,
``r0(h) = |J(z0 + h dz) - J(z0)| = O(h)`` and ``r1(h) = |J(z0 + h dz) - J(z0) - h dJ| = O(h^2)``
(``assert_taylor_slopes`` on ``hs = 1e-3 2^-k``, ``k = 0..4``), with the start condition ``h0 |dJ| / r1(h0) >= 10``
asserted per row (``assert_positive``). Forward and reverse mode agree, ``jvp(J)(z0; dz) = <grad J(z0), dz>``, at
round-off. Rematerialization changes memory, not values (Griewank and Walther 2000): the checkpointed gradient
equals the unrolled one at round-off. Undeclared modes raise ``ValueError`` (KICKOFF rule).

Rows: ``registry.select(family=f, ad_mode=mode)`` for ``f in ("sph", "vortex", "dem", "cfd_dem")``, keys starting
with the family prefix. Every test starts with ``case = require_ad_mode(entry, mode)``
(``cfdlab.registry.admodes``) and reaches the model only through that case. ``J(z) = objective(s0')`` with ``s0'``
the case's initial state whose velocity leaf (SPH) or blob positions (vortex) are replaced by ``z``; the objective
is the family's smoke objective built from the case fields (``sph_smoke_objective`` or ``vortex_objective`` with
``case.model``, ``case.stepper``, ``case.dt``, ``case.n_steps`` and ``checkpoint_inner``), so ``checkpoint_inner =
True`` is ``case.objective`` itself. Direction ``dz = jax.random.normal(jax.random.key(0), z0.shape)`` for every
row. ``n_ops`` of the round-off assertions: ``2 n_steps ops_per_step`` (jvp against vjp) and ``4 n_steps
ops_per_step`` (checkpointed against unrolled), contract section 6. The declaration test pins the section 6 table
as amended (Phase 09 amendments 16, 20 and 21). Contract: docs/design/phase-09.md sections 6 and 8. No
reference-registry key is used.

References
----------
- Griewank, A. and Walther, A. (2000), Algorithm 799: Revolve, ACM Transactions on Mathematical Software 26,
  19-45. doi:10.1145/347837.347846
- Farrell, P. E., Ham, D. A., Funke, S. W. and Rognes, M. E. (2013), Automated derivation of the adjoint of
  high-level transient finite element programs, SIAM J. Sci. Comput. 35, C369-C393. doi:10.1137/120873558
"""

from collections.abc import Callable
from typing import Any, get_args

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import ADMode, Case, SolverEntry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.sph.cases import sph_smoke_objective
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_positive,
    assert_roundoff,
    assert_taylor_slopes,
    observed_order,
)
from cfdlab.vortex.blobs import blob_velocity
from cfdlab.vortex.cases import blob_state, vortex_objective

pytestmark = pytest.mark.ad

FAMILIES = ("sph", "vortex", "dem", "cfd_dem")
ALL_MODES: tuple[ADMode, ...] = get_args(ADMode)
MIN_STEP_RATIO = 10.0  # start condition h0 |dJ| / r1(h0) >= 10 (contract section 6)
H0 = 1e-3  # contract section 6: fixed for every row
HS = tuple(H0 * 0.5**k for k in range(5))
DTYPE = "float64"
# contract section 6 as amended (Phase 09 amendments 16, 20 and 21): the rows declaring jvp and both reverse modes
REVERSE_ROWS = frozenset({"vortex.blobs.gaussian.rk4", "vortex.pse.gaussian.rk4"})
# rows declaring jvp only (reverse modes withdrawn by amendment 16, not restored by amendment 21)
JVP_ONLY_ROWS = frozenset({"sph.deltawcsph.wendland2.kdk"})


def _key(entry: SolverEntry) -> str:
    return entry.metadata.key


def _rows(mode: ADMode | None = None) -> tuple[SolverEntry, ...]:
    """Particle rows (``mode`` declared if given), keys starting with the family prefix."""
    return tuple(e for f in FAMILIES for e in registry.select(family=f, ad_mode=mode) if _key(e).startswith(f"{f}."))


def _params(mode: ADMode) -> list[Any]:
    return [pytest.param(e, id=_key(e)) for e in _rows(mode)]


def _leaf(entry: SolverEntry) -> Callable[[Any], Any]:
    """Return the perturbed leaf: SPH velocities, vortex blob positions (contract section 6)."""
    if entry.metadata.family == "sph":
        return lambda s: s.particles.velocities
    return lambda s: s.particles.positions


def _objective(entry: SolverEntry, case: Case, checkpoint_inner: bool) -> Callable[[Any], Any]:
    """``z -> J(s0 with the leaf replaced by z)`` through the family's smoke objective built from the case fields."""
    # the family selects the builder whose model and stepper types match the case
    build: Callable[..., Callable[[Any], Any]] = (
        sph_smoke_objective if entry.metadata.family == "sph" else vortex_objective
    )
    obj = build(case.model, case.stepper, case.dt, case.n_steps, checkpoint_inner=checkpoint_inner)
    leaf = _leaf(entry)
    s0 = case.state0

    def j(z: jax.Array) -> jax.Array:
        return obj(eqx.tree_at(leaf, s0, z))

    return j


def _setup(entry: SolverEntry, case: Case, checkpoint_inner: bool) -> tuple[Callable[[Any], Any], Any, Any]:
    j = _objective(entry, case, checkpoint_inner)
    z0 = jnp.asarray(_leaf(entry)(case.state0))
    dz = jax.random.normal(jax.random.key(0), z0.shape, dtype=z0.dtype)
    return j, z0, dz


def _jvp(j: Callable[[Any], Any], z0: Any, dz: Any) -> float:
    return float(jax.jit(lambda z, v: jax.jvp(j, (z,), (v,))[1])(z0, dz))


def _check_taylor(label: str, j: Callable[[Any], Any], z0: Any, dz: Any, dj: float) -> None:
    """Start condition and Taylor slopes on ``HS`` for the derivative ``dj`` under test."""
    jj = jax.jit(j)
    j0 = float(jj(z0))
    jh = [float(jj(z0 + h * dz)) for h in HS]
    r0 = [abs(v - j0) for v in jh]
    r1 = [abs(v - j0 - h * dj) for v, h in zip(jh, HS, strict=True)]
    ratio = HS[0] * abs(dj) / r1[0] if r1[0] > 0.0 else float("nan")
    p0, p1 = observed_order(HS, r0)[0], observed_order(HS, r1)[0]
    print(f"{label}: J0 {j0:.6f} dJ {dj:.6g} ratio {ratio:.4g} p0 {p0:.4f} p1 {p1:.4f} r1 {r1[0]:.3e}..{r1[-1]:.3e}")
    assert_positive([ratio - MIN_STEP_RATIO], scale=MIN_STEP_RATIO, label=f"{label}:start_ratio")
    assert_taylor_slopes(HS, r0, r1, scale=abs(j0), label=f"{label} taylor")


@pytest.mark.slow
@pytest.mark.parametrize("entry", _params("jvp"))
def test_jvp_taylor(entry: SolverEntry) -> None:
    """Taylor's theorem for the forward-mode derivative ``dJ = jvp(J)(z0; dz)`` (``r0 = O(h)``, ``r1 = O(h^2)``)."""
    case = require_ad_mode(entry, "jvp")
    j, z0, dz = _setup(entry, case, True)
    _check_taylor(f"{_key(entry)}:jvp", j, z0, dz, _jvp(j, z0, dz))


@pytest.mark.slow
@pytest.mark.parametrize("entry", _params("vjp_unrolled"))
def test_vjp_unrolled_taylor(entry: SolverEntry) -> None:
    """Taylor's theorem for ``dJ = <grad J(z0), dz>`` of the unrolled rollout, and jvp equals vjp at round-off.

    ``assert_roundoff(|jvp - vjp|, scale = |dJ|, n_ops = 2 n_steps ops_per_step)`` (forward and reverse mode compute
    the same directional derivative).
    """
    case = require_ad_mode(entry, "vjp_unrolled")
    j, z0, dz = _setup(entry, case, False)
    dj = float(jnp.vdot(jax.jit(jax.grad(j))(z0), dz))
    _check_taylor(f"{_key(entry)}:vjp_unrolled", j, z0, dz, dj)
    fwd = _jvp(j, z0, dz)
    assert_roundoff(
        fwd - dj,
        scale=abs(dj),
        n_ops=2 * case.n_steps * case.model.ops_per_step(),
        dtype=DTYPE,
        label=f"{_key(entry)}:jvp_vs_vjp",
    )


@pytest.mark.slow
@pytest.mark.parametrize("entry", _params("vjp_checkpointed"))
def test_vjp_checkpointed(entry: SolverEntry) -> None:
    """Rematerialization changes memory, not values (Griewank and Walther 2000): ``g_ckpt = g_plain`` at round-off.

    ``jax.grad`` of the objective with ``checkpoint_inner = True`` (``case.objective``) and ``False``:
    ``assert_array_roundoff(g_ckpt, g_plain, n_ops = 4 n_steps ops_per_step)``.
    """
    case = require_ad_mode(entry, "vjp_checkpointed")
    j_c, z0, _ = _setup(entry, case, True)
    j_p, _, _ = _setup(entry, case, False)
    g_c = np.asarray(jax.jit(jax.grad(j_c))(z0))
    g_p = np.asarray(jax.jit(jax.grad(j_p))(z0))
    assert g_c.shape == g_p.shape == z0.shape
    assert np.all(np.isfinite(g_c))
    assert float(np.max(np.abs(g_c))) > 0.0
    print(f"{_key(entry)}: max|g| {np.max(np.abs(g_c)):.4g} max|g_c - g_p| {np.max(np.abs(g_c - g_p)):.3e}")
    assert_array_roundoff(
        g_c, g_p, n_ops=4 * case.n_steps * case.model.ops_per_step(), dtype=DTYPE, label=f"{_key(entry)}:ckpt"
    )


UNDECLARED = [
    pytest.param(e, m, id=f"{_key(e)}-{m}") for e in _rows() for m in ALL_MODES if m not in e.metadata.ad_modes
]


@pytest.mark.parametrize(("entry", "mode"), UNDECLARED)
def test_undeclared_modes_raise(entry: SolverEntry, mode: ADMode) -> None:
    """Undeclared AD modes raise a ValueError naming the mode (KICKOFF rule; ``require_ad_mode``)."""
    with pytest.raises(ValueError, match=mode):
        require_ad_mode(entry, mode)


def test_declared_rows() -> None:
    """Contract section 6 declaration table as amended (Phase 09 amendments 16, 20 and 21).

    ``REVERSE_ROWS`` declare jvp and the unrolled and checkpointed reverse modes, ``JVP_ONLY_ROWS`` declare jvp,
    every other particle row declares ``"none"``; no row declares ``vjp_implicit``.
    """
    rows = _rows()
    keys = {_key(e) for e in rows}
    assert keys >= REVERSE_ROWS | JVP_ONLY_ROWS
    assert REVERSE_ROWS.isdisjoint(JVP_ONLY_ROWS)
    for e in rows:
        k = _key(e)
        want = {"jvp", "vjp_unrolled", "vjp_checkpointed"} if k in REVERSE_ROWS else {"none"}
        want = {"jvp"} if k in JVP_ONLY_ROWS else want
        assert set(e.metadata.ad_modes) == want, f"{k}: declares {sorted(e.metadata.ad_modes)}"
    assert {_key(e) for e in _rows("vjp_unrolled")} == REVERSE_ROWS
    assert {_key(e) for e in _rows("vjp_checkpointed")} == REVERSE_ROWS
    assert {_key(e) for e in _rows("jvp")} == REVERSE_ROWS | JVP_ONLY_ROWS


@pytest.mark.slow  # measured 22.0 s loaded
def test_point_vortex_core_extension() -> None:
    """A core ``sigma^2 <= 0`` is the point vortex (``sigma -> 0`` limit, Phase 09 amendment 21), finite in AD.

    One blob ``Gamma = 2 pi`` at the origin, evaluated at ``(1, 0)``: the point-vortex velocity is ``(0, 1)`` exactly
    for ``sigma^2 = 0`` and ``-0.01``, and ``(0, 1 - exp(-50))`` for ``sigma^2 = 0.01``; the gradient of ``u_2`` in
    ``sigma^2`` is finite for every core and zero at ``sigma^2 <= 0`` (the extension is flat to all orders).
    """
    point = jnp.asarray([[1.0, 0.0]])

    def u2(s2: jax.Array) -> jax.Array:
        s = blob_state(np.zeros((1, 2)), np.asarray([2.0 * np.pi]), np.asarray([0.0]), np.asarray([1.0]))
        return blob_velocity(point, eqx.tree_at(lambda b: b.sigma2, s, s2[None]))[0, 1]

    for s2, want in ((0.0, 1.0), (-0.01, 1.0), (0.01, -float(np.expm1(-50.0)))):
        got = float(u2(jnp.asarray(s2)))
        assert_roundoff(got - want, scale=1.0, n_ops=8, dtype=DTYPE, label=f"point_vortex u2 s2={s2}")
        grad = float(jax.grad(u2)(jnp.asarray(s2)))
        assert np.isfinite(grad)
        if s2 <= 0.0:
            assert grad == 0.0

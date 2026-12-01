"""AD tier for the fsi row: forward-mode Taylor remainders and undeclared modes (Phase 7F, contract sections 6 and 8).

Laws. Taylor's theorem: for the true directional derivative ``dJ`` of ``J`` at ``x0`` along ``d``,
``r0(h) = |J(x0 + h d) - J(x0)| = O(h)`` and ``r1(h) = |J(x0 + h d) - J(x0) - h dJ| = O(h^2)``. The ``jvp`` mode is
checked with ``jax.jvp`` itself (forward derivative through the interface fixed point, ``optx.ImplicitAdjoint``),
never with ``grad`` (contract section 6). Undeclared modes raise ``ValueError`` (KICKOFF rule): the coupling loop
is a ``lax.while_loop``, so ``vjp_unrolled`` and ``vjp_checkpointed`` are not declared.

Rows: ``registry.select(family="fsi", ad_mode=mode)``. Every test starts with ``case = require_ad_mode(entry,
mode)`` and reaches the model only through it: ``(Phi, x0) = case_rollout(case, False)`` (real view of the final
state of the smoke case, amendment 7: 4 steps, ``n = 8``), ``J(x) = mean(Phi(x)^2) + <c, Phi(x)>`` with
``c = normal(key(5)) / sqrt(M)`` (Phase 11 objective), white-noise ``d`` from ``key(0)``; ``h0 = select_h0`` on the
ladder, start condition ``h0 |dJ| / r1(h0) >= 10`` (``assert_positive``), ``assert_taylor_slopes`` on
``h0 2^-k``, ``k = 0..4``. Contract: docs/design/phase-7F.md sections 6 and 8 (P7F-C10, family file). No
reference-registry key is used.

References
----------
- Farrell, P. E., Ham, D. A., Funke, S. W. and Rognes, M. E. (2013), Automated derivation of the adjoint of
  high-level transient finite element programs, SIAM J. Sci. Comput. 35, C369-C393. doi:10.1137/120873558
- Degroote, J., Bathe, K.-J. and Vierendeels, J. (2009), Performance of a new partitioned procedure versus a
  monolithic procedure in fluid-structure interaction, Comput. Struct. 87. doi:10.1016/j.compstruc.2008.11.013
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.taylor import case_rollout, select_h0, step_sequence, taylor_remainders
from cfdlab.core.interfaces import SolverEntry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_positive, assert_taylor_slopes, observed_order

pytestmark = pytest.mark.ad

FSI_KEY = "fsi1d.acoustics.ale.piston.iqnils"
DECLARED = frozenset({"jvp", "vjp_implicit"})  # contract section 6
UNDECLARED = ("vjp_unrolled", "vjp_checkpointed")


def _key(entry: SolverEntry) -> str:
    return entry.metadata.key


JVP_ROWS = tuple(registry.select(family="fsi", ad_mode="jvp"))


def test_fsi_row_declarations() -> None:
    """Contract section 6 declaration table: the fsi family is the piston row with ``jvp`` and ``vjp_implicit``."""
    rows = registry.select(family="fsi")
    assert [_key(e) for e in rows] == [FSI_KEY]
    assert rows[0].metadata.ad_modes == DECLARED
    assert [_key(e) for e in JVP_ROWS] == [FSI_KEY]


@pytest.mark.parametrize("entry", [pytest.param(e, id=_key(e)) for e in JVP_ROWS])
def test_jvp_taylor_fsi(entry: SolverEntry) -> None:
    """Taylor's theorem (Farrell et al. 2013) for the forward derivative ``dJ = jax.jvp(J, (x0,), (d,))``.

    ``case = require_ad_mode(entry, "jvp")``, ``(Phi, x0) = case_rollout(case, False)``, the Phase 11 objective,
    ``h0 = select_h0``, start condition ``h0 |dJ| / r1(h0) >= 10``, ``assert_taylor_slopes(scale = |J(x0)|)``.
    """
    case = require_ad_mode(entry, "jvp")
    phi, x0 = case_rollout(case, False)
    m = int(jax.eval_shape(phi, x0).size)
    c = jax.random.normal(jax.random.key(5), (m,), dtype=x0.dtype) / float(np.sqrt(m))

    def objective(x: jax.Array) -> jax.Array:
        y = phi(x)
        return jnp.mean(y**2) + jnp.vdot(c, y)

    j = jax.jit(objective)
    d = jax.random.normal(jax.random.key(0), x0.shape, dtype=x0.dtype)
    dj = float(jax.jit(lambda x, v: jax.jvp(objective, (x,), (v,))[1])(x0, d))
    h0 = select_h0(j, x0, d, dj)
    rec = taylor_remainders(j, x0, d, dj, step_sequence(h0))
    p0, p1 = observed_order(rec.hs, rec.r0)[0], observed_order(rec.hs, rec.r1)[0]
    label = f"{_key(entry)}-jvp"
    print(f"{label}: J0 {rec.j0:.5g} dJ {dj:.5g} h0 {h0:g} ratio {rec.start_ratio:.4g} p0 {p0:.4f} p1 {p1:.4f}")
    assert_positive([rec.start_ratio - 10.0], scale=10.0, label=f"{label}:start_ratio")
    assert_taylor_slopes(rec.hs, rec.r0, rec.r1, scale=abs(rec.j0), label=f"{label} taylor")


UNDECLARED_CASES = [
    pytest.param(e, mode, id=f"{_key(e)}-{mode}") for e in registry.select(family="fsi") for mode in UNDECLARED
]


@pytest.mark.parametrize(("entry", "mode"), UNDECLARED_CASES)
def test_undeclared_ad_modes_raise_fsi(entry: SolverEntry, mode: Any) -> None:
    """Undeclared AD modes raise a clear ValueError naming the key (KICKOFF rule; ``require_ad_mode``)."""
    with pytest.raises(ValueError, match=rf"{_key(entry)}.*not declared"):
        require_ad_mode(entry, mode)

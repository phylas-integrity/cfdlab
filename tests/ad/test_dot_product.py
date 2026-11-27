"""AD tier: the dot-product test of every registry row with a reverse mode (criterion P11-C01).

Law. The adjoint identity of the tangent and adjoint models of a differentiable map ``Phi`` at ``x0``:
``<w, J v> = <J^T w, v>`` for all ``v`` and ``w`` (the dot-product test, Griewank and Walther 2008, chapter 3).
It is linear in ``v`` and ``w``, so it needs no step choice and covers every reverse row, ``fv1d.*`` included.

Every case obtains its ``Case`` from ``require_ad_mode(entry, mode)`` (``cfdlab.registry.admodes``) for the reverse
mode and for ``"jvp"`` (the tangent side is a declared mode, contract Q2) and reaches the model only through it.
``(Phi, x0) = case_rollout(case, flag)`` (``cfdlab.adjoint.taylor``, contract section 2.2) with ``flag = True`` for
``vjp_checkpointed`` and ``False`` for ``vjp_unrolled`` and ``vjp_implicit``; ``v`` and ``w`` are white noise on
the real view from ``key(1)`` and ``key(2)``; ``dot_product_defect`` forms both sides. The defect is asserted at
round-off with ``assert_roundoff``: scale ``sum |w_i (J v)_i| + sum |(J^T w)_i v_i|`` and
``n_ops = n_steps ops_per_step + 2 N`` (``N`` the real-view length). Rows without a reverse mode must refuse every
reverse mode, and the swept pair count equals the count from metadata (no silent drop). Marks: rows whose case was
measured under 10 s are fast, every other row is ``slow`` (contract section 8 P11-C01). Contract:
docs/design/phase-11.md, sections 2.2, 6 and 8 P11-C01. No reference-registry key is used.

References
----------
- Griewank, A. and Walther, A. (2008), Evaluating Derivatives: Principles and Techniques of Algorithmic
  Differentiation, 2nd ed., SIAM. doi:10.1137/1.9780898717761
"""

from typing import Any

import jax
import pytest

from cfdlab import registry
from cfdlab.adjoint.taylor import case_rollout, dot_product_defect
from cfdlab.core.interfaces import ADMode, SolverEntry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_roundoff, roundoff_atol

pytestmark = pytest.mark.ad

REVERSE_MODES: tuple[ADMode, ...] = ("vjp_unrolled", "vjp_checkpointed", "vjp_implicit")
CHECKPOINT_FLAG = {"vjp_unrolled": False, "vjp_checkpointed": True, "vjp_implicit": False}
TANGENT_KEY = 1  # contract section 2.2: key(1) the tangent v, key(2) the cotangent w
COTANGENT_KEY = 2

# measured fast (each case under 10 s, contract section 8 P11-C01): the dg rows and the spectral 1D rows; every
# other row, and any row a later phase adds, is slow until measured
FAST_KEYS = frozenset(
    {
        "dg1d.advection.upwind.p3.ssprk3",
        "dg1d.advection.central.p3.ssprk3",
        "dg2d.advection.upwind.p2.ssprk3",
        "spectral.burgers1d",
        "spectral.ks1d",
    }
)
# idle re-timing 2026-11-24 (gates.md quiet window): these (key, mode) pairs measured under 10 s each, fast
FAST_PAIRS = frozenset(
    {
        ("fv1d.advection.rusanov.pc.ssprk3", "vjp_checkpointed"),
        ("fv1d.advection.rusanov.pc.ssprk3", "vjp_unrolled"),
        ("fv1d.burgers.rusanov.pc.ssprk3", "vjp_checkpointed"),
        ("fv1d.burgers.rusanov.pc.ssprk3", "vjp_unrolled"),
        ("spectral.ins2d.vorticity", "vjp_unrolled"),
        ("spectral.ins2d.vorticity", "vjp_checkpointed"),
        ("spectral.ins2d.kolmogorov", "vjp_unrolled"),
        ("spectral.ins2d.kolmogorov", "vjp_checkpointed"),
        ("spectral.ins3d.rotational", "vjp_unrolled"),
        ("spectral.ins3d.rotational", "vjp_checkpointed"),
        ("fv1d.euler.rusanov.pc.ssprk3", "vjp_checkpointed"),
        ("fv1d.advection.rusanov.weno5z.ssprk3", "vjp_checkpointed"),
        ("fv1d.burgers.hll.weno5js.ssprk3", "vjp_checkpointed"),
    }
)


def _key(entry: SolverEntry) -> str:
    return entry.metadata.key


PAIRS: tuple[tuple[SolverEntry, ADMode], ...] = tuple(
    (e, m) for e in registry.ALL for m in REVERSE_MODES if m in e.metadata.ad_modes
)
NON_REVERSE = tuple(e for e in registry.ALL if not any(m in e.metadata.ad_modes for m in REVERSE_MODES))


def _param(entry: SolverEntry, mode: ADMode) -> Any:
    """``pytest.param`` with id ``<key>-<mode>``, ``slow`` unless the row or pair is measured fast."""
    fast = _key(entry) in FAST_KEYS or (_key(entry), mode) in FAST_PAIRS
    marks = () if fast else (pytest.mark.slow,)
    return pytest.param(entry, mode, id=f"{_key(entry)}-{mode}", marks=marks)


@pytest.mark.parametrize(("entry", "mode"), [_param(e, m) for e, m in PAIRS])
def test_dot_product_registry(entry: SolverEntry, mode: ADMode) -> None:
    """Adjoint identity ``<w, J v> = <J^T w, v>`` of the rollout at round-off (Griewank and Walther 2008, ch. 3)."""
    case = require_ad_mode(entry, mode)
    require_ad_mode(entry, "jvp")
    phi, x0 = case_rollout(case, CHECKPOINT_FLAG[mode])
    v = jax.random.normal(jax.random.key(TANGENT_KEY), x0.shape, x0.dtype)
    w0 = jax.eval_shape(phi, x0)
    w = jax.random.normal(jax.random.key(COTANGENT_KEY), w0.shape, w0.dtype)
    rec = dot_product_defect(phi, x0, v, w)
    n_ops = case.n_steps * case.model.ops_per_step() + 2 * x0.size
    defect = rec.lhs - rec.rhs
    tol = roundoff_atol(n_ops, rec.scale, x0.dtype)
    print(f"{_key(entry)}-{mode}: defect {abs(defect):.3e} scale {rec.scale:.4g} tol {tol:.3e} n_ops {n_ops}")
    assert_roundoff(defect, scale=rec.scale, n_ops=n_ops, dtype=x0.dtype, label=f"{_key(entry)}-{mode} dot product")


def test_reverse_rows_declare_consistently() -> None:
    """Undeclared reverse modes raise ValueError (KICKOFF rule) and the swept pair count equals the metadata count."""
    for entry in NON_REVERSE:
        for mode in REVERSE_MODES:
            with pytest.raises(ValueError, match=rf"{_key(entry)}.*not declared"):
                require_ad_mode(entry, mode)
    from_metadata = sum(len(set(REVERSE_MODES) & set(e.metadata.ad_modes)) for e in registry.ALL)
    print(f"dot-product pairs: {len(PAIRS)} (metadata {from_metadata}); non-reverse rows {len(NON_REVERSE)}")
    assert len(PAIRS) == from_metadata
    assert len(NON_REVERSE) + len({_key(e) for e, _ in PAIRS}) == len(registry.ALL)

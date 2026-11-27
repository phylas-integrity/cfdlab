"""Unit tier: ensembles of registry rollouts batched by ``vmap`` equal per-member loops (criterion P11-C08).

Law. ``vmap`` is a program transformation that does not change the mathematical result, and the members of an
ensemble are independent (Leutbecher and Palmer 2008, ensemble forecasting): member ``m`` of
``ensemble_rollout`` equals the single-member rollout of ``(s_m, p_m)`` up to round-off. Rows (contract Q7, one
per family with a reverse mode): ``fv1d.burgers.rusanov.pc.ssprk3``, ``spectral.burgers1d``,
``fd2d.ins.vorticity.arakawa``, ``dg1d.advection.upwind.p3.ssprk3`` and ``fd2d.ins.mac.projection``. Each case is
``require_ad_mode(entry, "jvp")`` (the forward program; no derivative is taken); ``M = 4`` members from
``perturbed_states(jax.random.key(7), case.state0, 4, 0.01)``; policy ``TwoLevel(case.n_steps // g)`` with
``g = gcd(case.n_steps, 4)``. The reference is a Python loop over one jitted single-member rollout (the same
function object for every member, so it compiles once). Per member and leaf ``assert_array_roundoff(vmap, loop,
n_ops = case.n_steps ops_per_step)``; bitwise equality is printed, never asserted (contract risk R4). The
parameter ensemble scales ``params["nu"]`` by ``(0.8, 0.9, 1.1, 1.2)`` with ``batch_params = True`` for the two
rows that have ``nu``. Unit checks: ``perturbed_states`` shapes and member 0 differs from ``state0``; ``M = 1``
equals the single rollout; a mismatched batch raises ValueError. Contract: docs/design/phase-11.md sections 3.13
and 8 P11-C08. No reference-registry key is used.

References
----------
- M. Leutbecher, T. N. Palmer, Ensemble forecasting, J. Comput. Phys. 227 (7), 3515-3539, 2008,
  doi:10.1016/j.jcp.2007.02.014.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.checkpoint import TwoLevel
from cfdlab.core.interfaces import Case
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_array_roundoff, roundoff_atol
from cfdlab.uq.ensembles import ensemble_rollout, perturbed_states

pytestmark = pytest.mark.unit

ROWS = (
    "fv1d.burgers.rusanov.pc.ssprk3",
    "spectral.burgers1d",
    "fd2d.ins.vorticity.arakawa",
    "dg1d.advection.upwind.p3.ssprk3",
    "fd2d.ins.mac.projection",
)
NU_ROWS = ("fd2d.ins.vorticity.arakawa", "fd2d.ins.mac.projection")
N_MEMBERS = 4
ENSEMBLE_KEY = 7
SCALE = 0.01
NU_FACTORS = (0.8, 0.9, 1.1, 1.2)
SMALL_ROW = "fv1d.burgers.rusanov.pc.ssprk3"  # cheapest row, used by the unit checks


def _case(key: str) -> Case:
    return require_ad_mode(registry.get(key), "jvp")


def _policy(case: Case) -> TwoLevel:
    """``TwoLevel(n_steps // g)`` with ``g = gcd(n_steps, 4)`` (the Phase 05 schedule, contract section 2.2)."""
    return TwoLevel(case.n_steps // math.gcd(case.n_steps, 4))


def _ensemble(case: Case, states0: Any, params: Any, batch_params: bool) -> Any:
    run = eqx.filter_jit(ensemble_rollout)
    return run(
        _policy(case),
        case.model,
        case.stepper,
        states0,
        params,
        dt=case.dt,
        n_steps=case.n_steps,
        batch_params=batch_params,
    )


def _single_fn(case: Case) -> Any:
    """One jitted single-member rollout ``(s, p) -> final state``; reused for every member (compiles once)."""
    policy = _policy(case)

    @eqx.filter_jit
    def one(s: Any, p: Any) -> Any:
        return policy.rollout(case.model, case.stepper, s, t0=0, dt=case.dt, n_steps=case.n_steps, params=p)

    return one


def _member(tree: Any, m: int) -> Any:
    return jax.tree.map(lambda a: a[m], tree)


def _compare(key: str, case: Case, out: Any, refs: list[Any], tag: str) -> None:
    """Assert every member and leaf of ``out`` equals the loop reference at round-off; print bitwise and magnitudes."""
    n_ops = case.n_steps * case.model.ops_per_step()
    for m, ref in enumerate(refs):
        got_leaves = jax.tree.leaves(_member(out, m))
        ref_leaves = jax.tree.leaves(ref)
        assert len(got_leaves) == len(ref_leaves)
        for i, (g, r) in enumerate(zip(got_leaves, ref_leaves, strict=True)):
            assert g.shape == r.shape
            assert g.dtype == r.dtype
            diff = float(np.max(np.abs(np.asarray(g) - np.asarray(r))))
            scale = float(np.max(np.abs(np.asarray(r))))
            tol = roundoff_atol(n_ops, scale, "float64")
            bitwise = bool(jnp.array_equal(g, r))
            print(f"{tag} {key} m{m} leaf{i}: diff {diff:.3e} scale {scale:.4g} tol {tol:.3e} bitwise={bitwise}")
            assert_array_roundoff(g, r, n_ops=n_ops, dtype="float64", label=f"{tag}.{key}.m{m}.leaf{i}")


@pytest.mark.parametrize("key", ROWS)
def test_state_ensemble_equals_loop(key: str) -> None:
    """``vmap`` does not change the result: member m equals the jitted single rollout of ``s_m`` (round-off)."""
    case = _case(key)
    states0 = perturbed_states(jax.random.key(ENSEMBLE_KEY), case.state0, N_MEMBERS, SCALE)
    out = _ensemble(case, states0, case.params, batch_params=False)
    one = _single_fn(case)
    refs = [one(_member(states0, m), case.params) for m in range(N_MEMBERS)]
    _compare(key, case, out, refs, "state")


def _nu_params(case: Case) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Batched ``params`` with ``nu * (0.8, 0.9, 1.1, 1.2)`` and the matching per-member parameter dicts."""
    nu = float(case.params["nu"])
    nus = [nu * f for f in NU_FACTORS]
    batched = {**case.params, "nu": jnp.asarray(nus, jnp.float64)}
    members = [{**case.params, "nu": jnp.asarray(v, jnp.float64)} for v in nus]
    return batched, members


@pytest.mark.parametrize("key", NU_ROWS)
def test_parameter_ensemble(key: str) -> None:
    """Parameter ensemble (``batch_params = True``): member m equals the single rollout with ``nu_m`` (round-off)."""
    case = _case(key)
    states0 = perturbed_states(jax.random.key(ENSEMBLE_KEY), case.state0, N_MEMBERS, SCALE)
    batched, members = _nu_params(case)
    out = _ensemble(case, states0, batched, batch_params=True)
    one = _single_fn(case)
    refs = [one(_member(states0, m), members[m]) for m in range(N_MEMBERS)]
    _compare(key, case, out, refs, "param")


def test_perturbed_states_registry_shapes() -> None:
    """Section 3.13: every leaf gains the leading member axis, keeps its dtype, and member 0 differs from state0."""
    for key in ROWS:
        case = _case(key)
        out = perturbed_states(jax.random.key(ENSEMBLE_KEY), case.state0, N_MEMBERS, SCALE)
        assert jax.tree.structure(out) == jax.tree.structure(case.state0)
        for got, leaf in zip(jax.tree.leaves(out), jax.tree.leaves(case.state0), strict=True):
            assert got.shape == (N_MEMBERS, *leaf.shape)
            assert got.dtype == leaf.dtype
            nonzero = leaf != 0
            assert bool(jnp.any(nonzero))
            assert not bool(jnp.any((got[0] == leaf) & nonzero))


def test_single_member_equals_single_rollout() -> None:
    """``M = 1``: the ensemble of one member is the single rollout (vmap of a size-one axis, round-off)."""
    case = _case(SMALL_ROW)
    states0 = perturbed_states(jax.random.key(ENSEMBLE_KEY), case.state0, 1, SCALE)
    out = _ensemble(case, states0, case.params, batch_params=False)
    ref = _single_fn(case)(_member(states0, 0), case.params)
    _compare(SMALL_ROW, case, out, [ref], "single")


def _mismatched_states(case: Case) -> tuple[Any, Any, bool]:
    s = perturbed_states(jax.random.key(ENSEMBLE_KEY), case.state0, N_MEMBERS, SCALE)
    bad = {"a": s, "b": s[:3]}
    return bad, case.params, False


def _mismatched_params(case: Case) -> tuple[Any, Any, bool]:
    s = perturbed_states(jax.random.key(ENSEMBLE_KEY), case.state0, N_MEMBERS, SCALE)
    batched, _ = _nu_params(case)
    return s, {**batched, "nu": batched["nu"][:3]}, True


MISMATCH_RULES = {
    "states0_leading_lengths": (SMALL_ROW, _mismatched_states, "states0"),
    "params_leading_length": ("fd2d.ins.mac.projection", _mismatched_params, "params"),
}


@pytest.mark.parametrize("rule", sorted(MISMATCH_RULES))
def test_invalid_config_raises(rule: str) -> None:
    """Section 3.13 ValueError rule: batched leaves with different leading lengths are rejected before any work."""
    key, build, field = MISMATCH_RULES[rule]
    case = _case(key)
    states0, params, batch_params = build(case)
    with pytest.raises(ValueError, match=field):
        ensemble_rollout(
            _policy(case),
            case.model,
            case.stepper,
            states0,
            params,
            dt=case.dt,
            n_steps=case.n_steps,
            batch_params=batch_params,
        )

"""`cfdlab.registry.admodes.require_ad_mode` (contract docs/design/phase-03.md section 8).

KICKOFF rule "undeclared AD modes raise a clear error": the documented AD entry point returns the smoke case
only for a declared mode and raises ValueError naming the key otherwise.
"""

import dataclasses

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.fixtures import HARNESS_ENTRIES

pytestmark = pytest.mark.unit

FV = tuple(e for e in registry.select(family="fv") if e.metadata.key.startswith("fv1d."))
JVP_ONLY = [e for e in FV if e.metadata.ad_modes == frozenset({"jvp"})]
REVERSE = ("vjp_unrolled", "vjp_checkpointed")


def test_declared_mode_returns_smoke_case():
    """A declared mode returns entry.smoke_case(): same state, step and count (PC advection, vjp_checkpointed)."""
    entry = registry.get("fv1d.advection.rusanov.pc.ssprk3")
    case = require_ad_mode(entry, "vjp_checkpointed")
    ref = entry.smoke_case()
    assert (case.dt, case.n_steps) == (ref.dt, ref.n_steps)
    assert bool(jnp.all(case.state0 == ref.state0))


def test_jvp_only_rows():
    """Section 9: exactly 5 fv rows declare jvp only (minmod, superbee, MC and ENO reconstructions)."""
    assert len(JVP_ONLY) == 5
    assert {e.metadata.key.split(".")[3] for e in JVP_ONLY} == {"muscl_mc", "eno3", "muscl_superbee", "muscl_minmod"}
    assert require_ad_mode(JVP_ONLY[0], "jvp").n_steps == 16


@pytest.mark.parametrize("mode", REVERSE)
@pytest.mark.parametrize("entry", JVP_ONLY, ids=lambda e: e.metadata.key)
def test_undeclared_reverse_mode_raises(entry, mode):
    """jvp-only rows reject reverse modes with a message naming the key and the declared modes."""
    with pytest.raises(ValueError, match=rf"{entry.metadata.key}: AD mode '{mode}' not declared; declared: \['jvp'\]"):
        require_ad_mode(entry, mode)


@pytest.mark.parametrize("entry", FV, ids=lambda e: e.metadata.key)
def test_vjp_implicit_undeclared_everywhere(entry):
    """No fv row declares vjp_implicit (explicit SSPRK3 rows): require_ad_mode raises for all 12."""
    with pytest.raises(ValueError, match="not declared"):
        require_ad_mode(entry, "vjp_implicit")


def test_undeclared_mode_does_not_build_case():
    """The check runs before the smoke case is built: a counting smoke_case is never called on rejection."""
    calls = []
    base = HARNESS_ENTRIES[0]

    def smoke():
        calls.append(1)
        return base.smoke_case()

    entry = dataclasses.replace(
        base, metadata=dataclasses.replace(base.metadata, ad_modes=frozenset({"jvp"})), smoke_case=smoke
    )
    with pytest.raises(ValueError, match="not declared"):
        require_ad_mode(entry, "vjp_unrolled")
    assert calls == []
    require_ad_mode(entry, "jvp")
    assert calls == [1]

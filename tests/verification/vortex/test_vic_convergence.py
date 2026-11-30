"""P09-C06 vortex-in-cell remeshing moments (contract section 8; file name per amendment 20).

M4' (Monaghan 1985) reproduces polynomials of degree 2, so remeshing onto the cell centres (Koumoutsakos and Leonard
1995) conserves ``sum Gamma``, the linear impulse and the second moments ``J = sum Gamma x x^T`` to round-off. Checked
on the VIC row's smoke lattice and on the scattered state after 10 VIC steps without remeshing. The VIC row's
circulation over a run is in tests/verification/vortex/test_vortex_invariants.py. No VIC accuracy order is claimed in
Phase 09 (open question 6). Contract: docs/design/phase-09.md sections 3.9 and 8. No reference-registry key.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.tolerances import assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import BlobState, linear_impulse, second_moments, total_circulation
from cfdlab.vortex.cases import make_vic, smoke_lattice
from cfdlab.vortex.stepping import FloatRK4
from cfdlab.vortex.vic import VICRemeshStepper, remesh

pytestmark = pytest.mark.verification


def _state(kind: str) -> BlobState:
    model = make_vic()
    s0 = smoke_lattice(model.cap)
    if kind == "smoke_lattice":
        return s0
    s, _ = integrate(
        make_vic(remesh_every=0),
        VICRemeshStepper(inner=FloatRK4()),
        s0,
        t0=0.0,
        dt=0.01,
        n_snapshots=1,
        recorder=SnapshotRecorder((), 10),
        params={},
    )
    return s


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["smoke_lattice", "after_10_steps"])
def test_remesh_moments(kind, record_property):
    """M4' remeshing conserves sum Gamma, the impulse and the second moments (moment conditions to degree 2)."""
    model = make_vic()
    s = _state(kind)
    r = remesh(s, model.staggered, model.kernel)
    a = np.asarray(s.particles.active)
    g = np.abs(np.asarray(s.gamma))[a]
    x = np.asarray(s.particles.positions)[a]
    n_ops = 16 * model.cap
    checks = {
        "circulation": (
            float(jnp.abs(total_circulation(r) - total_circulation(s))),
            float(g.sum()),
        ),
        "impulse": (
            float(jnp.max(jnp.abs(linear_impulse(r) - linear_impulse(s)))),
            float(np.sum(g * np.max(np.abs(x), axis=1))),
        ),
        "second_moments": (
            float(jnp.max(jnp.abs(second_moments(r) - second_moments(s)))),
            float(np.sum(g * np.sum(x * x, axis=1))),
        ),
    }
    assert int(jnp.sum(r.particles.active)) == 256
    for name, (defect, scale) in checks.items():
        record_property(name, {"defect": defect, "scale": scale})
        assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype="float64", label=f"vic_remesh_{name}_{kind}")

"""Time-integrated Taylor-Green decay of transport-velocity SPH (criterion P09-C04, conductor ruling OQ3).

``TransportVelocitySPH`` (Adami, Hu and Adams 2013) with the ``TVFKDK`` kick-drift-kick on the periodic
Taylor-Green vortex (Taylor and Green 1937): ``U = 1``, ``nu = 0.01`` (``Re = 100``), regular ``n x n`` lattice,
``h = 3 dx``, Wendland C2, ``c0 = 10``, ``p_b = rho0 c0^2``, summation density, ``T = 0.5`` and
``dt = T / ceil(T / min(0.25 h / (c0 + 1), 0.125 h^2 / nu))``. The kinetic energy of the exact solution decays as
``exp(-16 pi^2 nu t)`` (from ``nu Lap u = -8 pi^2 nu u``); ``lambda_h`` is the least-squares slope of ``log KE(t)``
over every step with ``t in [0.05, 0.5]`` and the error is ``|lambda_h / (-16 pi^2 nu) - 1|``.

Gate (human ruling 2026-11-28, docs/decisions/gates.md "Phase 09 C04 and C05 human rulings"; Phase 09 amendment
19): over ``n = 32, 48, 64`` the error decreases strictly (``assert_positive`` on the successive differences) and
the error at ``n = 64`` is at most ``TVF_ERROR_BOUND = 1e-2``, the particle-disorder floor named in the S-TVF
diagnosis (BLOCKERS.md P09-C04). The fitted order is reported with ``record_property`` and not asserted (the order
fit ``2 +/- 0.15`` of contract section 8 is replaced by the ruling). The linear momentum is at round-off at every
level (``scale = max_t sum m |v|``, ``n_ops = steps x ops_per_step``). Expected from S-TVF on the same code: errors
9.04e-2, 2.68e-2, 5.44e-3, fitted order 3.99. The fast test checks the gate on two measured S-TVF sequences that
must fail it: cycle 2 (not monotone) and the semi-discrete part (monotone, above the bound at ``n = 64``).

References
----------
- Adami, S., Hu, X. Y. and Adams, N. A. (2013). A transport-velocity formulation for smoothed particle
  hydrodynamics. J. Comput. Phys. 241, 292-307. doi:10.1016/j.jcp.2013.01.043
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones. Proc. R. Soc.
  Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.particles.cell_list import CellListSpec
from cfdlab.sph.cases import taylor_green_state
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.tvf import TVFKDK, make_tvf
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_positive,
    assert_roundoff,
    assert_within_band,
    observed_order,
)

pytestmark = pytest.mark.verification

LEVELS = (32, 48, 64)
H_RATIO = 3.0
C0 = 10.0
NU = 0.01
T_END = 0.5
FIT_START_DIVISOR = 10  # fit window t >= T_END / 10 = 0.05 (section 8), tested on the integer step index
TVF_ERROR_BOUND = 1.0e-2  # human ruling 2026-11-28 (docs/decisions/gates.md), Phase 09 amendment 19
# Measured S-TVF sequences (BLOCKERS.md P09-C04) that the gate must reject.
STVF_CYCLE2 = (5.54e-2, 3.85e-3, 1.22e-2)  # A term removed: not monotone
STVF_SEMI_DISCRETE = (4.71e-2, 2.14e-2, 1.22e-2)  # |semi-discrete part|: monotone, above the bound at n = 64


def _decay_run(n: int, *, background_pressure_factor: float = 1.0) -> dict[str, Any]:
    """Run the P09-C04 case at level ``n``; return the error, momentum drift and its round-off scale."""
    h = H_RATIO / n
    eos = TaitEOS(rho0=1.0, c0=C0)
    spec = CellListSpec(
        lower=(0.0, 0.0),
        upper=(1.0, 1.0),
        periodic=(True, True),
        cutoff=2.0 * h,
        max_per_cell=64,
        max_neighbours=192,
        ndim=2,
    )
    model = make_tvf(
        eos=eos,
        h=h,
        cap=n * n,
        spec=spec,
        background_pressure=background_pressure_factor * eos.rho0 * C0**2,
        nu=NU,
    )
    s0, _ = taylor_green_state(n, h_ratio=H_RATIO)
    n_steps = math.ceil(T_END / min(0.25 * h / (C0 + 1.0), 0.125 * h * h / NU))
    dt = T_END / n_steps
    stepper = TVFKDK()
    ss0 = stepper.init(model, s0, 0.0, dt, {})
    m = eos.rho0 * s0.particles.volumes
    p0 = jnp.sum(m[:, None] * s0.particles.velocities, axis=0)

    def body(carry: Any, _: Any) -> tuple[Any, Any]:
        s, ss = carry
        s, ss = stepper.step(model, s, ss, 0.0, dt, {})
        v = s.particles.velocities
        ke = 0.5 * jnp.sum(m * jnp.sum(v**2, axis=-1))
        drift = jnp.max(jnp.abs(jnp.sum(m[:, None] * v, axis=0) - p0))
        scale = jnp.max(jnp.sum(m[:, None] * jnp.abs(v), axis=0))
        return (s, ss), (ke, drift, scale, s.nl_overflow)

    scan = jax.jit(lambda c: jax.lax.scan(body, c, None, length=n_steps))
    _, (ke, drift, scale, overflow) = scan((s0, ss0))
    ts = dt * np.arange(1, n_steps + 1)
    sel = FIT_START_DIVISOR * np.arange(1, n_steps + 1) >= n_steps  # t_k = k T_END / n_steps >= T_END / 10
    lam = float(np.polyfit(ts[sel], np.log(np.asarray(ke)[sel]), 1)[0])
    exact = -16.0 * math.pi**2 * NU
    scale0 = float(jnp.max(jnp.sum(m[:, None] * jnp.abs(s0.particles.velocities), axis=0)))
    return {
        "err": abs(lam / exact - 1.0),
        "signed": lam / exact - 1.0,
        "drift": float(jnp.max(drift)),
        "scale": max(scale0, float(jnp.max(scale))),
        "n_ops": n_steps * model.ops_per_step(),
        "overflow": bool(jnp.any(overflow)),
        "n_steps": n_steps,
    }


def _check_gate(errs: tuple[float, ...] | list[float], *, label: str) -> None:
    """Apply the ruled P09-C04 gate: strict monotone decrease over the levels and the bound at the finest level."""
    assert_positive(np.asarray(errs[:-1]) - np.asarray(errs[1:]), scale=float(errs[0]), label=f"{label}:monotone")
    assert_within_band(float(errs[-1]), ref=0.0, band=TVF_ERROR_BOUND, label=f"{label}:bound_n64", band_kind="proposed")


def test_gate_rejects_measured_failing_sequences():
    """Negative controls of the ruled P09-C04 gate on measured S-TVF sequences (BLOCKERS.md P09-C04).

    Cycle 2 (A term removed) is not monotone; the semi-discrete part is monotone but 1.22e-2 > 1e-2 at n = 64.
    """
    with pytest.raises(ToleranceError, match="monotone"):
        _check_gate(STVF_CYCLE2, label="tvf_tg:control_cycle2")
    with pytest.raises(ToleranceError, match="bound_n64"):
        _check_gate(STVF_SEMI_DISCRETE, label="tvf_tg:control_semi_discrete")


@pytest.mark.slow  # measured 250 s for the three levels on the loaded laptop
def test_tvf_taylor_green_decay_order(record_property):
    """Taylor-Green kinetic-energy decay rate -16 pi^2 nu (Taylor and Green 1937) of TVF (Adami, Hu and Adams 2013).

    Ruled gate (human ruling 2026-11-28, amendment 19): errors strictly decrease over n = 32, 48, 64 and the n = 64
    error is at most 1e-2; the fitted order is recorded, not asserted; linear momentum at round-off at every level.
    """
    runs = [_decay_run(n) for n in LEVELS]
    errs = [r["err"] for r in runs]
    order, local = observed_order([1.0 / n for n in LEVELS], errs)
    record_property("tvf_tg_levels", list(LEVELS))
    record_property("tvf_tg_errors", errs)
    record_property("tvf_tg_signed_errors", [r["signed"] for r in runs])
    record_property("tvf_tg_fitted_order", order)
    record_property("tvf_tg_local_orders", local)
    record_property("tvf_tg_momentum_drift", [r["drift"] for r in runs])
    for n, r in zip(LEVELS, runs, strict=True):
        assert not r["overflow"], f"neighbour-list overflow at n = {n}"
        assert_roundoff(r["drift"], scale=r["scale"], n_ops=r["n_ops"], dtype="float64", label=f"tvf_tg:momentum_n{n}")
    _check_gate(errs, label="tvf_tg")

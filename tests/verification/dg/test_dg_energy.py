"""P07-C07: DG energy stability, upwind non-increasing and central conserving (contract section 8).

Semi-discrete energy identity of nodal DG for linear advection (Hesthaven and Warburton 2008, sections 4.1 and
6.5): ``dE/dt = sum_K J_K u_K^T M du_K/dt = -(theta/2) sum_faces |beta.n| [u]^2`` (``theta = 1`` upwind, 0 central),
so the upwind energy is non-increasing and the central energy conserved. Fully discrete: strong stability of
SSPRK3 for semi-negative linear operators under a step restriction (Sun and Shu 2019, doi:10.1137/18M122892X);
the central energy drift of SSPRK3 converges at the stepper order 3.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.fv.laws import LinearAdvection
from cfdlab.fv.riemann.fluxes import Rusanov
from cfdlab.testing.tolerances import assert_convergence_order, assert_positive, assert_roundoff
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.verification


def _u0_1d(x):
    return 0.5 + jnp.sin(2.0 * jnp.pi * x) + 0.3 * jnp.cos(4.0 * jnp.pi * x + 0.7)


def _u0_2d(x):
    xx, yy = x[..., 0], x[..., 1]
    return 0.5 + jnp.sin(2 * jnp.pi * xx) * jnp.cos(2 * jnp.pi * yy) + 0.3 * jnp.sin(2 * jnp.pi * (xx + 2 * yy) + 0.4)


def _op1d(p, flux, k=16):
    return DGOperator1D(DGMesh1D(k, p, 0.0, 1.0), LinearAdvection(1.0), Rusanov() if flux == "upwind" else flux)


def _setup(dim, p, flux):
    if dim == 1:
        op = _op1d(p, "upwind" if flux == "upwind" else CentralFlux())
        s = _u0_1d(op.mesh.coordinates("dof"))
    else:
        op = DGAdvectionOperator2D(
            DGTriangleMesh((6, 6), p, (0.0, 0.0), (1.0, 1.0)), (1.0, 0.5), 1.0 if flux == "upwind" else 0.0
        )
        s = _u0_2d(op.mesh.coordinates("dof"))[..., None]
    rng = np.random.default_rng(0)
    return op, s + 0.1 * jnp.asarray(rng.standard_normal(s.shape))


_CASES = [(1, p, f) for p in (1, 2, 3, 4) for f in ("upwind", "central")]
_CASES += [(2, p, f) for p in (1, 2, 3) for f in ("upwind", "central")]


@pytest.mark.parametrize(("dim", "p", "flux"), _CASES)
def test_semidiscrete_energy_identity(dim, p, flux):
    """``<dE/du, du/dt> = sum_K J_K u_K^T M du_K`` equals ``jump_dissipation`` at round-off; upwind rate < 0.

    Smooth data plus ``0.1 normal`` (``default_rng(0)``); 1D K = 16, 2D 6 x 6 boxes. Scale ``sum |u M du| +
    |terms|``, n_ops ``4 n_loc^2``.
    """
    op, s = _setup(dim, p, flux)
    du = op.rhs(s)
    summands = np.asarray(jnp.einsum("kic,kij,kjc->kij", s, op._mass(s), du))
    rate = float(np.sum(summands))
    terms = float(op.jump_dissipation(s))
    scale = float(np.sum(np.abs(summands))) + abs(terms)
    n_loc = int(s.shape[1])
    print(f"dim={dim} p={p} {flux}: rate={rate:.4e} terms={terms:.4e} defect={rate - terms:.3e} scale={scale:.3e}")
    assert_roundoff(
        rate - terms, scale=scale, n_ops=4 * n_loc**2, dtype="float64", label=f"dg.energy.{dim}d.p{p}.{flux}"
    )
    if flux == "upwind":
        assert_positive([-rate], scale=scale, label=f"dg.energy.{dim}d.p{p}.upwind_sign")


def _energies(model, s0, dt, n):
    """Energies ``E_0 .. E_n`` of ``n`` SSPRK3 steps (one ``lax.scan``)."""
    stepper = SSPRK3()
    ss0 = stepper.init(model, s0, 0.0, dt, {})

    def body(carry, _):
        s, ss, t = carry
        s, ss = stepper.step(model, s, ss, t, dt, {})
        return (s, ss, t + dt), model.operator.energy(s)

    _, es = jax.lax.scan(body, (s0, ss0, jnp.asarray(0.0)), None, length=n)
    return np.concatenate([[float(model.operator.energy(s0))], np.asarray(es)])


@pytest.mark.parametrize("cfl", [0.1, 0.2, 0.3, 0.5])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_upwind_energy_nonincreasing_fully_discrete(p, cfl, operator_model):
    """Upwind 1D DG with SSPRK3, ``dt = 2 cfl h / (p + 1)^2``, 400 steps: ``E_{k+1} <= E_k`` at every step.

    ``assert_roundoff(max(E_{k+1} - E_k, 0), scale = E_k + E_{k+1}, n_ops = ops_per_step)`` at the worst step.
    """
    op = _op1d(p, "upwind")
    model = operator_model(op)
    dt = 2.0 * cfl * op.mesh.h() / (p + 1) ** 2
    e = _energies(model, _u0_1d(op.mesh.coordinates("dof")), dt, 400)
    inc = np.maximum(np.diff(e), 0.0)
    scales = e[:-1] + e[1:]
    k = int(np.argmax(inc / scales))
    print(f"p={p} cfl={cfl}: max dE={np.max(np.diff(e)):.3e} E0={e[0]:.4f}")
    assert_roundoff(
        float(inc[k]), scale=float(scales[k]), n_ops=model.ops_per_step(), dtype="float64", label=f"dg.ssp.p{p}.{cfl}"
    )


@pytest.mark.parametrize("p", [1, 2, 3])
def test_central_energy_drift_order(p, operator_model):
    """Central 1D DG with SSPRK3, ``T = 0.25``: ``|E(T) - E(0)|`` converges at the stepper order 3.

    ``dt_j = (0.2 h / (p + 1)^2) / 2^j`` adjusted to an integer step count, j = 0..4; ``reference_abs = E0``,
    ``n_ops_hint = K (p + 1)^2`` (one energy evaluation).
    """
    op = _op1d(p, CentralFlux())
    model = operator_model(op)
    s0 = _u0_1d(op.mesh.coordinates("dof"))
    dts, drifts = [], []
    for j in range(5):
        n = math.ceil(0.25 / ((0.2 * op.mesh.h() / (p + 1) ** 2) / 2**j))
        dt = 0.25 / n
        e = _energies(model, s0, dt, n)
        dts.append(dt)
        drifts.append(abs(float(e[-1] - e[0])))
    e0 = float(op.energy(s0))
    print(f"p={p}: E0={e0:.4f} drifts={drifts}")
    assert_convergence_order(
        dts, drifts, expected=3.0, reference_abs=e0, label=f"dg.central_drift.p{p}", n_ops_hint=16 * (p + 1) ** 2
    )

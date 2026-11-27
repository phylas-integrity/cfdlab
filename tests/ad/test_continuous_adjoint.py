"""Discrete against continuous adjoint of inviscid Burgers before the shock (criterion P11-C04).

Law (Giles and Pierce 2000, section 5): discretize-then-differentiate and differentiate-then-discretize converge
to the same continuous gradient; the discrete adjoint of a consistent scheme of order ``p`` converges to the
continuous adjoint at order ``p`` on smooth solutions. Row ``fv1d.burgers.rusanov.pc.ssprk3`` (design
``space_order = 1``), gated by ``require_ad_mode(entry, "vjp_checkpointed")``. Levels ``n = 128, 256, 512, 1024``
from ``make_model(cls, n = n, boundary = "periodic")``, ``SSPRK3``, ``T = 0.2``, ``n_steps = ceil(T / (0.5 h /
0.70))`` (CFL 0.5 against ``max |u0| <= 0.70``; 36, 72, 144, 287 steps), ``dt = T / n_steps``.

Discrete side: 6-point Gauss cell averages ``u0_i`` and ``w_i``, ``J_h(u0) = h sum_i w_i u_i(T)`` through
``integrate`` (one snapshot of ``n_steps`` steps, ``checkpoint_inner = True``), ``g_i = (dJ_h / du0_i) / h``.
Continuous side: ``characteristic_adjoint_cell_averages`` (``lambda(x0, 0) = w(x0 + u0(x0) T)``, exact for
``T < T_s``; ``T <= T_s / 3`` is asserted with ``T_s = burgers_shock_time`` on 20001 points). Assertions:
``assert_convergence_order`` of ``max_i |g_i - lambda_i|`` and of ``h sum_i |g_i - lambda_i|`` at expected order
1, ``reference_abs = max |lambda|``. ``test_characteristic_adjoint_formula`` re-derives the continuous side on the
same data by the change-of-variables identity of contract section 3.4 (``assert_roundoff``), so the reference is
checked independently of the scheme.

Limitation, recorded and not gated (contract Q5): the WENO5-JS row ``fv1d.burgers.hll.weno5js.ssprk3`` with the
same comparison converges at 2.0, not at its design order 5 (``n = 128, 256, 512``: 2.572e-4, 3.049e-5,
7.572e-6; the point-value comparison is 2.0 as well), so it is not run here. Contract: docs/design/phase-11.md
sections 3.4, 8 P11-C04 and 17 (Q5).

References
----------
- Giles, M. B. and Pierce, N. A. (2000), An introduction to the adjoint approach to design, Flow, Turbulence and
  Combustion 65, 393-415. doi:10.1023/A:1011430410075
- Whitham, G. B. (1974; reissued 1999), Linear and Nonlinear Waves, section 2.8, Wiley. doi:10.1002/9781118032954
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.continuous_burgers import (
    burgers_shock_time,
    characteristic_adjoint,
    characteristic_adjoint_cell_averages,
)
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.fv.cases import make_model
from cfdlab.fv.models import BurgersRusanovPC
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.testing.tolerances import assert_convergence_order, assert_positive, assert_roundoff, observed_order
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.ad

KEY = "fv1d.burgers.rusanov.pc.ssprk3"
T = 0.2
CFL = 0.5
U_MAX = 0.70  # bound of max |u0| used for the a priori step (0.5 + 0.16 + 0.04)
LEVELS = (128, 256, 512, 1024)
N_GAUSS = 6
_TWO_PI = 2.0 * np.pi


def _u0(x: Any) -> Any:
    """P11-C04 initial data (the Phase 03 Burgers smoke data)."""
    return 0.5 + 0.16 * jnp.sin(_TWO_PI * x + 0.3) + 0.04 * jnp.cos(3.0 * _TWO_PI * x + 1.1)


def _w(x: Any) -> Any:
    """P11-C04 weight of the linear functional ``J = int w u(., T)``."""
    return 1.0 + 0.5 * jnp.sin(_TWO_PI * x) + 0.2 * jnp.cos(2.0 * _TWO_PI * x + 0.4)


def _ddx(f: Any, x: Any) -> Any:
    """Exact derivative of an elementwise function by forward AD (tangent of ones)."""
    return jax.jvp(f, (x,), (jnp.ones_like(x),))[1]


def _gauss_averages(f: Any, n: int) -> jax.Array:
    """``N_GAUSS``-point Gauss-Legendre cell averages of ``f`` on ``n`` uniform cells of ``[0, 1]``."""
    xi, wq = np.polynomial.legendre.leggauss(N_GAUSS)
    h = 1.0 / n
    x = (jnp.arange(n, dtype=jnp.float64)[:, None] + 0.5 * (jnp.asarray(xi)[None, :] + 1.0)) * h
    return jnp.sum(0.5 * jnp.asarray(wq)[None, :] * f(x), axis=1)


def _n_steps(n: int) -> int:
    """``ceil(T / (CFL h / U_MAX))``: 36, 72, 144, 287 for the four levels."""
    return math.ceil(T / (CFL * (1.0 / n) / U_MAX))


def _level(n: int) -> tuple[float, float]:
    """Return ``(max_i |g_i - lambda_i|, h sum_i |g_i - lambda_i|)`` on ``n`` cells."""
    model = make_model(BurgersRusanovPC, n=n, boundary="periodic")
    h = 1.0 / n
    n_steps = _n_steps(n)
    dt = T / n_steps
    w_avg = _gauss_averages(_w, n)

    def j_h(u0: jax.Array) -> jax.Array:
        s, _ = integrate(
            model,
            SSPRK3(),
            u0,
            t0=0.0,
            dt=dt,
            n_snapshots=1,
            recorder=SnapshotRecorder((), n_steps),
            params={},
            checkpoint_inner=True,
        )
        return h * jnp.sum(w_avg * s[:, 0])

    u0_avg = _gauss_averages(_u0, n)[:, None]
    g = jax.jit(jax.grad(j_h))(u0_avg)[:, 0] / h
    lam = characteristic_adjoint_cell_averages(_u0, _w, n=n, lower=0.0, upper=1.0, t_final=T, n_gauss=N_GAUSS)
    err = jnp.abs(g - lam)
    return float(jnp.max(err)), float(h * jnp.sum(err))


@pytest.fixture(scope="module")
def ladder() -> dict[str, Any]:
    """Gate on the row's declared mode, check the shock margin, and measure the four levels once."""
    entry = registry.get(KEY)
    require_ad_mode(entry, "vjp_checkpointed")
    assert entry.metadata.space_order == 1
    x = jnp.linspace(0.0, 1.0, 20001)
    t_s = burgers_shock_time(_ddx(_u0, x))
    assert_positive([t_s / 3.0 - T], scale=t_s, label="T <= T_s / 3")
    lam_ref = float(jnp.max(jnp.abs(characteristic_adjoint(_u0, _w, x, T))))
    rows = [_level(n) for n in LEVELS]
    hs = [1.0 / n for n in LEVELS]
    out = {"hs": hs, "max": [r[0] for r in rows], "l1": [r[1] for r in rows], "lam_ref": lam_ref, "t_s": t_s}
    for norm in ("max", "l1"):
        fit, local = observed_order(hs, out[norm])
        print(f"{norm}: errs {[f'{e:.4e}' for e in out[norm]]} local {[f'{p:.3f}' for p in local]} fit {fit:.3f}")
    print(f"T_s = {t_s:.4f}, max |lambda| = {lam_ref:.4f}, steps {[_n_steps(n) for n in LEVELS]}")
    return out


def test_discrete_adjoint_converges_max_norm(ladder: dict[str, Any]):
    """Giles and Pierce (2000): the Rusanov discrete adjoint converges to lambda(., 0) at order 1 (max norm)."""
    assert_convergence_order(
        ladder["hs"], ladder["max"], expected=1.0, reference_abs=ladder["lam_ref"], label=f"{KEY} adjoint max"
    )


def test_discrete_adjoint_converges_l1_norm(ladder: dict[str, Any]):
    """Giles and Pierce (2000): the Rusanov discrete adjoint converges to lambda(., 0) at order 1 (L1 norm)."""
    assert_convergence_order(
        ladder["hs"], ladder["l1"], expected=1.0, reference_abs=ladder["lam_ref"], label=f"{KEY} adjoint L1"
    )


def test_characteristic_adjoint_formula():
    """Contract section 3.4: d/d eps of int w(x0 + u T) u (1 + u' T) dx0 at u0 along delta is int lambda delta.

    4096-point periodic trapezoid sums of the P11-C04 data (spectrally accurate for these entire periodic
    integrands, Trefethen and Weideman 2014, doi:10.1137/130932132); scale sum_q |lambda_q delta_q| h,
    n_ops = 4096 * 20.
    """
    m = 4096
    xq = jnp.arange(m, dtype=jnp.float64) / m

    def delta(x: Any) -> Any:
        return jnp.cos(_TWO_PI * x + 0.5)

    def functional(eps: Any) -> Any:
        u = _u0(xq) + eps * delta(xq)
        du = _ddx(_u0, xq) + eps * _ddx(delta, xq)
        return jnp.mean(_w(xq + u * T) * u * (1.0 + du * T))

    _, dj = jax.jvp(functional, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    terms = characteristic_adjoint(_u0, _w, xq, T) * delta(xq)
    scale = float(jnp.mean(jnp.abs(terms)))
    defect = float(dj - jnp.mean(terms))
    print(f"formula defect {defect:.3e}, scale {scale:.6e}")
    assert_roundoff(defect, scale=scale, n_ops=m * 20, dtype=np.float64, label="characteristic adjoint formula")

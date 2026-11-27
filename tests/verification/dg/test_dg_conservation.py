"""P07-C07: elementwise and global conservation of nodal DG (contract section 8).

Discrete conservation of the strong-form DG scheme (Hesthaven and Warburton 2008, sections 2.2 and 6.2): on GLL
nodes ``w^T Dr = e_p^T - e_0^T`` and ``1^T M M^{-1} e = 1``, so ``(h/2) w . du_K/dt = -(F_{K+1/2} - F_{K-1/2})``
(1D) and ``int_K du/dt = -sum_faces int F_n`` (2D) hold in exact arithmetic for any data; summed over a periodic
mesh the totals are constant under any Runge-Kutta step. The TVB limiter (Cockburn and Shu 1989) replaces a
flagged cell by a linear function with the same mean.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.testing.tolerances import assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.verification

TWO_PI = 2.0 * jnp.pi


def _advection(x):
    return 0.5 + jnp.sin(TWO_PI * x) + 0.3 * jnp.cos(4.0 * jnp.pi * x + 0.7)


def _burgers(x):
    return 1.0 + 0.2 * jnp.sin(TWO_PI * x)


def _euler(x):
    xx = x[..., 0]
    w = jnp.stack(
        [1 + 0.2 * jnp.sin(TWO_PI * xx), 0.5 + 0.1 * jnp.cos(TWO_PI * xx), 1 + 0.1 * jnp.sin(TWO_PI * xx + 0.3)], -1
    )
    return Euler1D(1.4).from_primitive(w)


def _smooth2d(x):
    xx, yy = x[..., 0], x[..., 1]
    return 0.5 + jnp.sin(TWO_PI * xx) * jnp.cos(TWO_PI * yy) + 0.3 * jnp.sin(TWO_PI * (xx + 2 * yy) + 0.4)


_LAWS = {
    "advection-upwind": (lambda: LinearAdvection(1.0), Rusanov, _advection),
    "advection-central": (lambda: LinearAdvection(1.0), CentralFlux, _advection),
    "burgers-rusanov": (Burgers, Rusanov, _burgers),
    "euler-hllc": (lambda: Euler1D(1.4), HLLC, _euler),
}


def _op1d(law, p, k):
    make_law, flux, data = _LAWS[law]
    op = DGOperator1D(DGMesh1D(k, p, 0.0, 1.0), make_law(), flux())
    return op, data(op.mesh.coordinates("dof"))


_ELEMENTWISE = [("advection-upwind", p) for p in (1, 2, 3, 4)] + [("advection-central", p) for p in (1, 2, 3, 4)]
_ELEMENTWISE += [("burgers-rusanov", 2), ("burgers-rusanov", 4), ("euler-hllc", 2)]


@pytest.mark.parametrize(("law", "p"), _ELEMENTWISE)
def test_elementwise(law, p):
    """1D: ``(h/2) w . du_K = F_{K-1/2} - F_{K+1/2}`` per element and component at round-off.

    K = 16, smooth data with 5 percent multiplicative noise (``default_rng(0)``); per-element scale
    ``(h/2) w . |du_K| + |F_{K+1/2}| + |F_{K-1/2}|``, n_ops ``4 (p + 1)^2``, asserted at the worst ratio.
    """
    op, s = _op1d(law, p, 16)
    rng = np.random.default_rng(0)
    s = s * (1.0 + 0.05 * jnp.asarray(rng.standard_normal(s.shape)))
    du = np.asarray(op.rhs(s))
    w = 0.5 * op.mesh.h() * np.sum(np.asarray(op.mesh.reference.M), axis=1)
    f_r = np.asarray(op.face_fluxes(s))
    f_l = np.roll(f_r, 1, axis=0)
    defect = np.abs(np.einsum("j,kjc->kc", w, du) - (f_l - f_r))
    scale = np.einsum("j,kjc->kc", np.abs(w), np.abs(du)) + np.abs(f_r) + np.abs(f_l)
    idx = np.unravel_index(int(np.argmax(defect / scale)), defect.shape)
    print(f"{law} p={p}: worst {defect[idx]:.3e} scale {scale[idx]:.3e}")
    assert_roundoff(
        float(defect[idx]),
        scale=float(scale[idx]),
        n_ops=4 * (p + 1) ** 2,
        dtype="float64",
        label=f"dg.cons.{law}.p{p}",
    )


@pytest.mark.parametrize("flux", ["upwind", "central"])
@pytest.mark.parametrize("p", [1, 2, 3])
def test_elementwise_2d(p, flux):
    """2D: ``J_K 1^T M du_K = -sum_faces sJ 1^T M_1 F_n`` per element at round-off (face-integral form).

    6 x 6 boxes, ``beta = (1, 0.5)``, smooth data with 5 percent multiplicative noise; ``M_1`` the 1D GLL face mass,
    ``F_n = (beta.n)(u^- + u^+)/2 - theta |beta.n| (u^+ - u^-)/2``; scale the summed magnitudes, n_ops ``4 n_p^2``.
    """
    theta = 1.0 if flux == "upwind" else 0.0
    op = DGAdvectionOperator2D(DGTriangleMesh((6, 6), p, (0.0, 0.0), (1.0, 1.0)), (1.0, 0.5), theta)
    s = _smooth2d(op.mesh.coordinates("dof"))[..., None]
    rng = np.random.default_rng(0)
    s = s * (1.0 + 0.05 * jnp.asarray(rng.standard_normal(s.shape)))
    du = np.asarray(op.rhs(s))[..., 0]
    geo = {k: np.asarray(v) for k, v in op.mesh.geometric.items()}
    wv = geo["J"][:, None] * np.sum(np.asarray(op.mesh.reference.M), axis=1)[None, :]
    u_m, u_p, bn = (np.asarray(a) for a in op._traces(s))
    fn = bn[..., None] * 0.5 * (u_m + u_p) - theta * np.abs(bn)[..., None] * 0.5 * (u_p - u_m)
    wf = geo["sJ"][..., None] * np.sum(np.asarray(ReferenceInterval(p).M), axis=1)[None, None, :]
    lhs, rhs = np.sum(wv * du, axis=1), -np.sum(wf * fn, axis=(1, 2))
    defect = np.abs(lhs - rhs)
    scale = np.sum(np.abs(wv * du), axis=1) + np.sum(np.abs(wf * fn), axis=(1, 2))
    k = int(np.argmax(defect / scale))
    n_p = int(s.shape[1])
    print(f"2d p={p} {flux}: worst {defect[k]:.3e} scale {scale[k]:.3e}")
    assert_roundoff(
        float(defect[k]), scale=float(scale[k]), n_ops=4 * n_p**2, dtype="float64", label=f"dg.cons2d.{flux}.p{p}"
    )


def _smoke(law):
    """Return the smoke configuration of contract section 4: (operator, state, dt, steps)."""
    if law == "advection2d-upwind":
        op = DGAdvectionOperator2D(DGTriangleMesh((4, 4), 2, (0.0, 0.0), (1.0, 1.0)), (1.0, 0.5), 1.0)
        return op, _smooth2d(op.mesh.coordinates("dof"))[..., None], 0.01, 16
    p, k, dt, n = {
        "advection-upwind": (3, 8, 0.012, 32),
        "advection-central": (3, 8, 0.006, 32),
        "burgers-rusanov": (2, 8, 0.015, 32),
        "euler-hllc": (2, 4, 0.016, 8),
    }[law]
    op, s = _op1d(law, p, k)
    return op, s, dt, n


@pytest.mark.parametrize("law", [*_LAWS, "advection2d-upwind"])
def test_global_conservation(law, operator_model):
    """Totals ``sum_K (h/2) w . u_K`` (1D) and ``sum_K J_K 1^T M u_K`` (2D) are constant under SSPRK3.

    Smoke configurations of contract section 4 through ``_OperatorModel``; ``assert_roundoff(max |T_n - T_0|,
    scale = max |T_0|, n_ops = n_steps ops_per_step)`` (the ``conservation`` invariant's tolerance).
    """
    op, s0, dt, n = _smoke(law)
    model = operator_model(op)
    s1, _ = integrate(model, SSPRK3(), s0, t0=0.0, dt=dt, n_snapshots=1, recorder=SnapshotRecorder((), n), params={})
    t0, t1 = np.asarray(model.conserved_totals(s0)), np.asarray(model.conserved_totals(s1))
    assert float(np.max(np.abs(np.asarray(s1) - np.asarray(s0)))) > 0.0
    drift = float(np.max(np.abs(t1 - t0)))
    print(f"{law}: totals {t0.tolist()} drift {drift:.3e}")
    assert_roundoff(
        drift,
        scale=float(np.max(np.abs(t0))),
        n_ops=n * model.ops_per_step(),
        dtype="float64",
        label=f"dg.global.{law}",
    )


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_limiter_preserves_means(p):
    """TVB with ``M = 0`` (minmod) on the smooth data flags cells and keeps every cell mean at round-off.

    K = 16; ``assert_roundoff(max |ub' - ub|, scale = max |ub|, n_ops = 2 (p + 1))``; at least one flagged cell
    makes the check non-vacuous.
    """
    op, s = _op1d("advection-upwind", p, 16)
    out, flags = TVBLimiter(0.0)(s, op.mesh)
    n_flag = int(np.sum(np.asarray(flags)))
    assert n_flag > 0
    ub, ub2 = np.asarray(op.cell_means(s)), np.asarray(op.cell_means(out))
    defect = float(np.max(np.abs(ub2 - ub)))
    print(f"p={p}: flagged {n_flag} cells, mean defect {defect:.3e}")
    assert_roundoff(
        defect, scale=float(np.max(np.abs(ub))), n_ops=2 * (p + 1), dtype="float64", label=f"dg.limiter_means.p{p}"
    )

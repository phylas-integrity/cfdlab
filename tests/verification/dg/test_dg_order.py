"""P07-C07: upwind nodal DG converges at order p + 1 for smooth linear advection (contract section 8).

A priori estimate for the upwind DG method (Hesthaven and Warburton 2008, ch. 4 and 6; Cockburn and Shu 1998):
``||u - u_h||_L2 = O(h^{p+1})`` for smooth periodic solutions. 1D: ``DGOperator1D`` with ``LinearAdvection(1)``
and Phase 03 ``Rusanov`` (the upwind flux for linear advection), 2D: ``DGAdvectionOperator2D`` with
``theta = 1``, ``beta = (1, 0.5)``; both integrated by ``RK4`` through ``_OperatorModel`` (conftest) with
``dt = T / ceil(T / min(0.5 h / (p + 1)^2, 0.25 h^{(p+1)/4}))`` so the time error stays below the space error.
The exact solution is the periodic translate of the initial data.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.reference2d import dubiner_vandermonde
from cfdlab.fem.quadrature import triangle_rule
from cfdlab.fv.laws import LinearAdvection
from cfdlab.fv.riemann.fluxes import Rusanov
from cfdlab.testing.tolerances import assert_convergence_order
from cfdlab.time.explicit import RK4
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.verification


def _u0_1d(x):
    return 0.5 + jnp.sin(2.0 * jnp.pi * x) + 0.3 * jnp.cos(4.0 * jnp.pi * x + 0.7)


def _u0_2d(x):
    xx, yy = x[..., 0], x[..., 1]
    return 0.5 + jnp.sin(2 * jnp.pi * xx) * jnp.cos(2 * jnp.pi * yy) + 0.3 * jnp.sin(2 * jnp.pi * (xx + 2 * yy) + 0.4)


def _dt(t_end, h, p):
    n = math.ceil(t_end / min(0.5 * h / (p + 1) ** 2, 0.25 * h ** ((p + 1) / 4)))
    return t_end / n, n


def _run(model, s0, dt, n):
    s, _ = integrate(model, RK4(), s0, t0=0.0, dt=dt, n_snapshots=1, recorder=SnapshotRecorder((), n), params={})
    return s


def _error_1d(op, s, t):
    """L2 error by the 12-point Gauss rule per element against ``u0(x - t)``."""
    ref = op.mesh.reference
    xg, wg = np.polynomial.legendre.leggauss(12)
    r = np.asarray(ref.r)
    interp = np.polynomial.legendre.legvander(xg, ref.order) @ np.linalg.inv(
        np.polynomial.legendre.legvander(r, ref.order)
    )
    x = np.asarray(op.mesh.coordinates("dof"))[..., 0]
    xq = x @ interp.T
    uq = np.asarray(s)[..., 0] @ interp.T
    ex = np.asarray(_u0_1d(jnp.asarray(xq - t)))
    return math.sqrt(float(np.sum(0.5 * op.mesh.h() * wg * (uq - ex) ** 2)))


@pytest.mark.parametrize(("p", "levels"), [(1, (64, 128, 256)), (2, (16, 32, 64)), (3, (8, 16, 32)), (4, (8, 16, 32))])
def test_order_1d(p, levels, operator_model):
    """1D upwind DG, ``T = 1``: L2 order ``p + 1`` (reference_abs ``||u0||_L2 = sqrt(0.795)``, hint 12 K)."""
    hs, errs = [], []
    for k in levels:
        op = DGOperator1D(DGMesh1D(k, p, 0.0, 1.0), LinearAdvection(1.0), Rusanov())
        s0 = _u0_1d(op.mesh.coordinates("dof"))
        dt, n = _dt(1.0, op.mesh.h(), p)
        hs.append(op.mesh.h())
        errs.append(_error_1d(op, _run(operator_model(op), s0, dt, n), 1.0))
    print(f"1d p={p} errs={errs}")
    assert_convergence_order(
        hs,
        errs,
        expected=float(p + 1),
        reference_abs=math.sqrt(0.795),
        label=f"dg.order1d.p{p}",
        n_ops_hint=12 * levels[-1],
    )


def _error_2d(op, s, t):
    """L2 error by ``triangle_rule(p + 4)`` per element against ``u0(x - beta t)``."""
    ref, p = op.mesh.reference, op.mesh.reference.order
    rule = triangle_rule(p + 4)
    pts, w = np.asarray(rule.points), np.asarray(rule.weights)
    vq = np.asarray(dubiner_vandermonde(p, jnp.asarray(2 * pts[:, 0] - 1), jnp.asarray(2 * pts[:, 1] - 1))[0])
    vn = np.asarray(dubiner_vandermonde(p, ref.r, ref.s)[0])
    interp = vq @ np.linalg.inv(vn)
    x = np.asarray(op.mesh.coordinates("dof"))
    xq = np.einsum("qn,knd->kqd", interp, x) - t * np.asarray(op.beta)
    uq = np.asarray(s)[..., 0] @ interp.T
    ex = np.asarray(_u0_2d(jnp.asarray(xq)))
    wk = 4.0 * np.asarray(op.mesh.geometric["J"])[:, None] * w[None, :]
    return math.sqrt(float(np.sum(wk * (uq - ex) ** 2)))


@pytest.mark.slow
@pytest.mark.parametrize(("p", "levels"), [(1, (16, 32, 64)), (2, (16, 32, 64)), (3, (8, 16, 32))])
def test_order_2d(p, levels, operator_model):
    """2D upwind DG, ``beta = (1, 0.5)``, ``T = 0.25``: L2 order ``p + 1`` (reference ``sqrt(0.545)``).

    ``h = 1/n``; ``n_ops_hint = (p + 4)^2 n_cells`` of the finest level (the error quadrature sum).
    """
    hs, errs = [], []
    for n in levels:
        op = DGAdvectionOperator2D(DGTriangleMesh((n, n), p, (0.0, 0.0), (1.0, 1.0)), (1.0, 0.5), 1.0)
        s0 = _u0_2d(op.mesh.coordinates("dof"))[..., None]
        dt, steps = _dt(0.25, 1.0 / n, p)
        hs.append(1.0 / n)
        errs.append(_error_2d(op, _run(operator_model(op), s0, dt, steps), 0.25))
    print(f"2d p={p} errs={errs}")
    n_cells = 2 * levels[-1] ** 2
    assert_convergence_order(
        hs,
        errs,
        expected=float(p + 1),
        reference_abs=math.sqrt(0.545),
        label=f"dg.order2d.p{p}",
        n_ops_hint=(p + 4) ** 2 * n_cells,
    )

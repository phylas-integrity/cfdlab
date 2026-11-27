"""Observed convergence orders of the Phase 01 finite-difference operators (criterion P01-C05).

Taylor-series truncation error of central (2/4/6), Lele compact (4/6) and upwind (1/3) stencils on
smooth periodic data, and of the central first derivative on a tanh-stretched grid with exact ghost data.
"""

import jax.numpy as jnp
import pytest

from cfdlab.fd.central import CentralDifference
from cfdlab.fd.compact import CompactDifference
from cfdlab.fd.upwind import UpwindDifference
from cfdlab.grids.stretched import StretchedGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order

pytestmark = pytest.mark.verification

TWO_PI = 2.0 * float(jnp.pi)


def _periodic_errors(levels, make_op, exact, d, ref_weight):
    """Return (hs, errs, reference_abs) for periodic ``sin(x)`` on ``[0, 2 pi)``.

    ``reference_abs = ref_weight / h_finest^d`` with ``max|u| = 1``.
    """
    hs, errs = [], []
    for n in levels:
        g = UniformGrid(shape=(n,), lower=(0.0,), upper=(TWO_PI,), halo=3)
        x = g.coordinates("cell")[..., 0]
        du = make_op().apply_periodic(jnp.sin(x), g)
        hs.append(float(g.spacing[0]))
        errs.append(float(jnp.max(jnp.abs(du - exact(x)))))
    return hs, errs, ref_weight / hs[-1] ** d


def _sum_abs(weights):
    return sum(abs(float(w)) for w in weights)


@pytest.mark.parametrize(
    ("order", "levels"),
    [(2, (32, 64, 128, 256, 512)), (4, (32, 64, 128, 256, 512)), (6, (16, 32, 64, 128))],
)
def test_central_order(order, levels):
    """Taylor truncation (Fornberg 1988): central first derivative of sin(x) is O(h^p)."""
    op = CentralDifference(order=order, axis=0)
    hs, errs, ref = _periodic_errors(levels, lambda: op, jnp.cos, 1, _sum_abs(op.weights))
    assert_convergence_order(
        hs, errs, expected=float(order), reference_abs=ref, label=f"fd.central{order}.d1", n_ops_hint=1
    )


@pytest.mark.parametrize(
    ("order", "levels"),
    [(2, (32, 64, 128, 256, 512)), (4, (16, 32, 64, 128, 256)), (6, (16, 24, 32, 48, 64))],
)
def test_central_second_derivative_order(order, levels):
    """Taylor truncation (Fornberg 1988): central second derivative of sin(x) is O(h^p)."""
    op = CentralDifference(order=order, axis=0, derivative=2)
    hs, errs, ref = _periodic_errors(levels, lambda: op, lambda x: -jnp.sin(x), 2, _sum_abs(op.weights))
    assert_convergence_order(
        hs, errs, expected=float(order), reference_abs=ref, label=f"fd.central{order}.d2", n_ops_hint=1
    )


@pytest.mark.parametrize(("order", "levels"), [(4, (16, 32, 64, 128, 256)), (6, (16, 24, 32, 48, 64))])
def test_compact_order(order, levels):
    """Lele (1992) compact scheme: first derivative of sin(x) is O(h^p) (Pade 4, Lele 6)."""
    op = CompactDifference(order=order, axis=0)
    alpha = float(op.lhs[0])
    weight = _sum_abs(op.rhs_weights) / (1.0 - 2.0 * alpha)
    hs, errs, ref = _periodic_errors(levels, lambda: op, jnp.cos, 1, weight)
    assert_convergence_order(
        hs, errs, expected=float(order), reference_abs=ref, label=f"fd.compact{order}.d1", n_ops_hint=1
    )


@pytest.mark.parametrize("direction", [1, -1], ids=["+1", "-1"])
@pytest.mark.parametrize(("order", "levels"), [(1, (64, 128, 256, 512, 1024)), (3, (32, 64, 128, 256, 512))])
def test_upwind_order(order, levels, direction):
    """Taylor truncation (Fornberg 1988): upwind-biased first derivative of sin(x) is O(h^q)."""
    op = UpwindDifference(order=order, axis=0, direction=direction)
    hs, errs, ref = _periodic_errors(levels, lambda: op, jnp.cos, 1, _sum_abs(op.weights))
    assert_convergence_order(
        hs, errs, expected=float(order), reference_abs=ref, label=f"fd.upwind{order}{direction:+d}.d1", n_ops_hint=1
    )


@pytest.mark.parametrize(
    ("order", "levels"),
    [(2, (32, 64, 128, 256)), (4, (32, 64, 128, 256)), (6, (32, 48, 64, 96, 128))],
)
def test_stretched_first_derivative_order(order, levels):
    """Chain rule du/dx = u_xi / x_xi on a tanh-stretched grid (Thompson et al. 1985): O(h_xi^p) with exact ghosts."""
    op = CentralDifference(order=order, axis=0)
    w = _sum_abs(op.weights)
    hs, errs = [], []
    ref = 0.0
    for n in levels:
        g = StretchedGrid(shape=(n,), lower=(0.0,), upper=(1.0,), maps=("tanh",), betas=(1.5,), halo=op.halo)
        xi = (jnp.arange(-op.halo, n + op.halo) + 0.5) / n
        x = g.map(xi, 0)
        du = op.apply_padded(jnp.sin(3.0 * x), g)
        xc = g.coordinates("cell")[..., 0]
        hs.append(1.0 / n)
        errs.append(float(jnp.max(jnp.abs(du - 3.0 * jnp.cos(3.0 * xc)))))
        ref = w * 1.0 * n / float(jnp.min(g.jacobian("cell")[..., 0]))
    assert_convergence_order(
        hs, errs, expected=float(order), reference_abs=ref, label=f"fd.stretched{order}.d1", n_ops_hint=1
    )

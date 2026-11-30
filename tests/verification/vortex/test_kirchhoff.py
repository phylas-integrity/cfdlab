"""P09-C06 Kirchhoff's elliptic vortex: rotation rate of the blob discretization (reference ``lamb_kirchhoff_ellipse``).

The rate ``Omega = omega a b / (a + b)^2`` is derived here with SymPy from the stream function of a uniform elliptic
patch (Lamb 1906, Art. 159): the interior stream function is quadratic, ``psi_i = A x^2 + B y^2`` with
``-Lap psi_i = omega``; matching ``psi`` and its normal derivative to the decaying exterior harmonic ``C + D xi + E
exp(-2 xi) cos 2 eta`` in elliptic coordinates on ``xi = xi_0`` (``a = c cosh xi_0``, ``b = c sinh xi_0``) gives
``A / B = b / a``; the boundary is a streamline in the frame rotating at ``Omega`` (relative stream function
proportional to ``x^2 / a^2 + y^2 / b^2``). The semi-discrete rate ``moment_rotation_rate`` of the elliptical-polar
blob lattice converges to it at order 2 in ``1 / n_rho``. Contract: docs/design/phase-09.md section 8 (P09-C06);
the test derives the value and never reads the stored number.
"""

import math

import jax.numpy as jnp
import pytest
import sympy as sp

from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.vortex.blobs import moment_rotation_rate, total_circulation
from cfdlab.vortex.cases import kirchhoff_ellipse

pytestmark = pytest.mark.verification

A_AX, B_AX, OMEGA = 1.0, 0.5, 1.0
N_RHO = (32, 48, 64, 96)


def _kirchhoff_rate() -> sp.Expr:
    """Derive Omega(a, b, omega) of Kirchhoff's elliptic vortex (Lamb 1906, Art. 159) symbolically."""
    a, b, w, c, xi, eta, x, y = sp.symbols("a b omega c xi eta x y", positive=True)
    A, B, C, D, E, Om = sp.symbols("A B C D E Omega")
    psi_i = (A * x**2 + B * y**2).subs({x: c * sp.cosh(xi) * sp.cos(eta), y: c * sp.sinh(xi) * sp.sin(eta)})
    psi_e = C + D * xi + E * sp.exp(-2 * xi) * sp.cos(2 * eta)
    # psi and its normal derivative continuous on xi_0, mode by mode (constant and cos 2 eta)
    eqs = [
        sp.integrate(sp.expand(f * mode), (eta, 0, 2 * sp.pi))
        for f in (psi_i - psi_e, sp.diff(psi_i - psi_e, xi))
        for mode in (sp.Integer(1), sp.cos(2 * eta))
    ]
    eqs.append(-2 * A - 2 * B - w)  # -Lap psi_i = omega
    ellipse = {c: sp.sqrt(a**2 - b**2)}
    eqs = [sp.simplify(e.subs(xi, sp.atanh(b / a)).subs(ellipse).rewrite(sp.sqrt)) for e in eqs]
    sol = sp.solve(eqs, [A, B, C, D, E], dict=True)[0]
    # rotating frame: psi_i + Omega (x^2 + y^2) / 2 is proportional to x^2 / a^2 + y^2 / b^2
    return sp.simplify(sp.solve(sp.Eq((sol[A] + Om / 2) * a**2, (sol[B] + Om / 2) * b**2), Om)[0])


@pytest.mark.slow
def test_kirchhoff_rotation_rate_order(record_property):
    """Blob ellipse rotation rate converges at order 2 to Kirchhoff's Omega = omega a b / (a + b)^2 (Lamb Art. 159)."""
    rate = _kirchhoff_rate()
    a, b, w = sp.symbols("a b omega", positive=True)
    assert sp.simplify(rate - w * a * b / (a + b) ** 2) == 0
    omega_ref = float(rate.subs({a: A_AX, b: B_AX, w: OMEGA}))
    record_property("Omega", omega_ref)
    errs, n_blobs = [], 0
    for n in N_RHO:
        s = kirchhoff_ellipse(A_AX, B_AX, OMEGA, n)
        n_blobs = int(jnp.sum(s.particles.active))
        circ = float(total_circulation(s))
        exact = math.pi * A_AX * B_AX * OMEGA
        scale = float(jnp.sum(jnp.abs(s.gamma)))
        assert_roundoff(abs(circ - exact), scale=scale, n_ops=n_blobs, dtype="float64", label=f"kirchhoff_circ{n}")
        errs.append(abs(float(moment_rotation_rate(s)) - omega_ref))
    record_property("errs", errs)
    assert_convergence_order(
        [1.0 / n for n in N_RHO],
        errs,
        expected=2.0,
        reference_abs=omega_ref,
        label="kirchhoff_rate",
        n_ops_hint=20 * n_blobs,
    )

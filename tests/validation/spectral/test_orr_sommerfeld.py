"""Chebyshev Poiseuille channel and the Orr-Sommerfeld critical Reynolds number (criterion P06-C07).

Laws and benchmark checked: (1) plane Poiseuille flow ``nu u'' = dpdx``, ``u(+-1) = 0``, whose exact
solution ``u = 1 - y^2`` for ``dpdx = -2 nu`` is a quadratic that Chebyshev collocation reproduces at
round-off (forward-error bound of a linear solve, Higham 2002, Thm 7.4); (2) the Orr-Sommerfeld
equation for ``U = 1 - y^2`` (Orszag 1971, eq. 1; Trefethen 2000, Program 40), whose eigenvalues
converge geometrically in the Chebyshev degree, so the critical point ``(alpha_c, Re_c)`` and the
least-stable phase speed at ``alpha = 1``, ``Re = 1e4`` self-converge exponentially; (3) Orszag's
published critical Reynolds number ``Re_c = 5772.22`` (registry key ``orszag1971_re_c``), which the
test reproduces by computing ``Re_c`` itself with ``critical_point`` at N = 48 in the standard
convention (channel half-width and centreline velocity), compared with ``assert_within_band`` using
the registry band and band kind.

The contract is docs/design/phase-06.md, section 8 P06-C07; build step 17. The basename also exists
under tests/unit/spectral: phase_gates.json (human-owned) names this path for P06-C07 and pytest runs
with ``--import-mode=importlib`` (the same ruling as amendment 7 for test_exponential.py).

References
----------
- S. A. Orszag, J. Fluid Mech. 50, 689-703, 1971, doi:10.1017/S0022112071002842.
- L. N. Trefethen, Spectral Methods in MATLAB, SIAM, 2000, doi:10.1137/1.9780898719598.
- N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, 2002,
  doi:10.1137/1.9780898718027.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.linalg.dense import DenseLU
from cfdlab.spectral.channel import FourierChebyshevGrid, PoiseuilleChannel
from cfdlab.spectral.chebyshev import ChebyshevDirichletProblem
from cfdlab.spectral.orr_sommerfeld import critical_point, max_growth, orr_sommerfeld_eigenvalues
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_exponential_convergence, assert_roundoff, assert_within_band

pytestmark = pytest.mark.validation

NU = 0.01
RE_LEVELS = (24, 32, 40)
RE_FINEST = 56
N_GATE = 48
MODE_LEVELS = (24, 32, 40)
MODE_FINEST = 80


@pytest.mark.parametrize("n", [4, 8, 16, 32, 64])
def test_poiseuille_exact(n):
    """Plane Poiseuille flow: ``nu u'' = -2 nu``, ``u(+-1) = 0`` gives ``u = 1 - y^2`` on every node.

    Forward-error scale ``||A^-1||_inf max_i(|A||u| + |b|)_i`` (Higham 2002, Thm 7.4), ``n_ops = N + 1``.
    """
    g = FourierChebyshevGrid(8, n, 2 * math.pi)
    got = np.asarray(PoiseuilleChannel(g, nu=NU).solve(-2 * NU, DenseLU(throw=True)))
    assert got.shape == (8, n + 1)
    y = np.asarray(g.wall_grid().coordinates("node")[:, 0], dtype=np.float64)
    exact = 1.0 - y**2
    a = np.asarray(ChebyshevDirichletProblem(g.wall_grid()).operator(jnp.float64).as_matrix())
    b = np.full(n - 1, -2.0)
    scale = float(np.max(np.abs(np.linalg.inv(a)).sum(axis=1)) * np.max(np.abs(a) @ np.abs(exact[1:-1]) + np.abs(b)))
    error = float(np.max(np.abs(got - exact[None, :])))
    assert_roundoff(error, scale=scale, n_ops=n + 1, dtype="float64", label=f"poiseuille_exact_N{n}")


def test_critical_reynolds_self_convergence():
    """Orr-Sommerfeld critical point: ``Re_c(N)`` converges geometrically to ``Re_c(56)`` (spectral accuracy).

    Orszag 1971; Trefethen 2000, Program 40. Levels N in {24, 32, 40} against N = 56.
    """
    _, re_fine = critical_point(RE_FINEST)
    errs = [abs(critical_point(n)[1] - re_fine) for n in RE_LEVELS]
    assert_exponential_convergence(list(RE_LEVELS), errs, reference_abs=re_fine, label="orr_sommerfeld_re_c_selfconv")


@pytest.mark.slow
def test_critical_reynolds_matches_orszag():
    """Benchmark: the computed ``Re_c`` at N = 48 equals Orszag's (1971) ``5772.22`` within the registry band.

    Standard plane-Poiseuille convention (half-width 1, centreline velocity 1); ``alpha_c`` is
    derived, not compared (the abstract states only ``Re_c``). The neutral curve has its minimum
    there, so the growth rate is negative at ``alpha_c +- 0.01`` for the same ``Re_c``.
    """
    ref = reference("orszag1971_re_c")
    alpha_c, re_c = critical_point(N_GATE)
    assert max(max_growth(N_GATE, alpha_c - 0.01, re_c), max_growth(N_GATE, alpha_c + 0.01, re_c)) < 0.0
    assert_within_band(re_c, ref=float(ref.value), band=ref.band, band_kind=ref.band_kind, label="orszag1971_re_c")


def _least_stable(n: int) -> complex:
    c = np.asarray(orr_sommerfeld_eigenvalues(n, 1.0, 1.0e4))
    return complex(c[int(np.argmax(c.imag))])


def test_least_stable_mode_converges():
    """Orr-Sommerfeld spectrum: the least-stable ``c`` at ``alpha = 1``, ``Re = 1e4`` converges geometrically.

    Trefethen 2000, Program 40 (unstable mode at Re = 1e4). Levels N in {24, 32, 40} against N = 80.
    """
    c_fine = _least_stable(MODE_FINEST)
    assert c_fine.imag > 0.0
    errs = [abs(_least_stable(n) - c_fine) for n in MODE_LEVELS]
    assert_exponential_convergence(
        list(MODE_LEVELS), errs, reference_abs=abs(c_fine), label="orr_sommerfeld_least_stable_c"
    )

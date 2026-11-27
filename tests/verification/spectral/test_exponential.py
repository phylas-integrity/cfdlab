"""Exponential (spectral) convergence on analytic manufactured solutions (criterion P06-C02).

Fourier collocation of ``-Lap u + u = f`` on the periodic box ``[0, 2 pi)^d`` and Chebyshev collocation and
Shen-Galerkin solutions of ``u'' = f``, ``u(+-1) = 0``: for data analytic in a strip (Fourier) or a Bernstein
ellipse (Chebyshev) the max-norm error at the grid nodes decays geometrically in N (Trefethen 2000, ch. 4 and
Thm 8; Canuto et al. 2006, sec. 2.2 and 6.4; Shen 1995, doi:10.1137/0916006). Exact solutions and sources are
generated with SymPy (Roache 2002, doi:10.1115/1.1436090). The predicted rates (Fourier ``ln(2 + sqrt 3) = 1.317``
per mode pair, Chebyshev ``ln((1 + sqrt 5) / 2) = 0.481``) are logged by ``assert_exponential_convergence`` but not
asserted: the measured rates are pre-asymptotic (contract section 8). No reference-registry key is used.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.linalg.dense import DenseLU
from cfdlab.spectral.chebyshev import ChebyshevDirichletProblem
from cfdlab.spectral.fourier import FourierGrid, helmholtz_solve
from cfdlab.spectral.shen import ShenDirichletBasis
from cfdlab.testing.tolerances import assert_exponential_convergence
from cfdlab.verification.mms import lambdify_jax, manufactured_source

pytestmark = pytest.mark.verification

X, Y = sp.symbols("x y", real=True)
FOURIER_LEVELS = (8, 12, 16, 20, 24, 28, 32)
CHEBYSHEV_LEVELS = (8, 16, 24, 32, 40, 48)
U_FOURIER_1D = 1 / (2 - sp.cos(X))
U_FOURIER_2D = 1 / ((2 - sp.cos(X)) * (2 - sp.cos(Y)))
U_CHEBYSHEV = 1 / (1 + 4 * X**2) - sp.Rational(1, 5)


def _max_error(got: jnp.ndarray, exact: jnp.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(got) - np.asarray(exact))))


def test_fourier1d_exponential():
    """Fourier collocation of ``-u'' + u = f``, ``u = 1/(2 - cos x)`` (pole strip ``|Im x| < ln(2 + sqrt 3)``).

    Geometric decay of the max-norm error in N (Trefethen 2000, Thm 3); ``helmholtz_solve`` with sigma 1.
    """
    exact = lambdify_jax(U_FOURIER_1D, (X,))
    source = manufactured_source(U_FOURIER_1D, lambda u: -sp.diff(u, X, 2) + u, (X,))
    errs = []
    for n in FOURIER_LEVELS:
        grid = FourierGrid((n,), (0.0,), (2 * np.pi,))
        x = grid.coordinates("node")
        errs.append(_max_error(helmholtz_solve(source(x), grid, 1.0), exact(x)))
    assert_exponential_convergence(list(FOURIER_LEVELS), errs, reference_abs=1.0, label="exp_fourier1d")


def test_fourier2d_exponential():
    """Fourier collocation of ``-Lap u + u = f``, ``u = 1/((2 - cos x)(2 - cos y))`` on ``[0, 2 pi)^2``.

    Tensor-product analyticity strip; geometric decay of the max-norm error in N (Trefethen 2000, ch. 3).
    """
    exact = lambdify_jax(U_FOURIER_2D, (X, Y))
    source = manufactured_source(U_FOURIER_2D, lambda u: -sp.diff(u, X, 2) - sp.diff(u, Y, 2) + u, (X, Y))
    errs = []
    for n in FOURIER_LEVELS:
        grid = FourierGrid((n, n), (0.0, 0.0), (2 * np.pi, 2 * np.pi))
        xy = grid.coordinates("node")
        errs.append(_max_error(helmholtz_solve(source(xy), grid, 1.0), exact(xy)))
    assert_exponential_convergence(list(FOURIER_LEVELS), errs, reference_abs=1.0, label="exp_fourier2d")


def test_chebyshev_collocation_exponential():
    """Chebyshev collocation of ``u'' = f``, ``u(+-1) = 0``, ``u = 1/(1 + 4x^2) - 1/5`` (poles at ``+-i/2``).

    Bernstein-ellipse analyticity gives geometric decay in N (Trefethen 2000, Thm 8);
    ``ChebyshevDirichletProblem(sigma=0).solve`` with ``DenseLU(throw=True)``.
    """
    exact = lambdify_jax(U_CHEBYSHEV, (X,))
    source = manufactured_source(U_CHEBYSHEV, lambda u: sp.diff(u, X, 2), (X,))
    errs = []
    for n in CHEBYSHEV_LEVELS:
        grid = ChebyshevGrid((n,), (-1.0,), (1.0,))
        x = grid.coordinates("node")
        got = ChebyshevDirichletProblem(grid, sigma=0.0).solve(source(x), DenseLU(throw=True))
        errs.append(_max_error(got, exact(x)))
    assert_exponential_convergence(list(CHEBYSHEV_LEVELS), errs, reference_abs=0.8, label="exp_chebyshev")


def test_shen_galerkin_exponential():
    """Shen-Galerkin (``phi_k = T_k - T_{k+2}``) solution of the same problem, error at the GL nodes.

    Spectral convergence of the Chebyshev-Galerkin method (Shen 1995; Canuto et al. 2006, sec. 6.4);
    ``ShenDirichletBasis.solve`` with ``DenseLU(throw=True)``.
    """
    exact = lambdify_jax(U_CHEBYSHEV, (X,))
    source = manufactured_source(U_CHEBYSHEV, lambda u: sp.diff(u, X, 2), (X,))
    errs = []
    for n in CHEBYSHEV_LEVELS:
        x = ChebyshevGrid((n,), (-1.0,), (1.0,)).coordinates("node")
        got = ShenDirichletBasis(n).solve(source(x), DenseLU(throw=True))
        errs.append(_max_error(got, exact(x)))
    assert_exponential_convergence(list(CHEBYSHEV_LEVELS), errs, reference_abs=0.8, label="exp_shen")

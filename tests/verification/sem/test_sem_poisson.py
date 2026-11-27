"""Spectral element Poisson: exponential convergence in p and exactness on degree-p solutions (P06-C08).

Laws: for an analytic solution the GLL Galerkin error of ``-Lap u = f`` on a fixed element mesh decays
exponentially in the order ``p`` (Patera 1984; Canuto et al. 2006, section 2.2.3); when ``u`` is a
polynomial of degree ``p`` vanishing at the ends, every bilinear and load integrand has degree at most
``2p - 2``, GLL quadrature is exact and so is the discrete solution (forward-error bound of Higham
2002, Thm 7.4). Contract: docs/design/phase-06.md section 8 P06-C08. No reference-registry key is used
(the exact solutions are closed forms).

References
----------
- A. T. Patera, J. Comput. Phys. 54, 468-488, 1984, doi:10.1016/0021-9991(84)90128-1.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM, 2002,
  doi:10.1137/1.9780898718027.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import Polynomial

from cfdlab.linalg.dense import DenseLU
from cfdlab.sem.mesh import SEMMesh
from cfdlab.sem.poisson import SEMPoisson
from cfdlab.testing.tolerances import assert_exponential_convergence, assert_roundoff

pytestmark = pytest.mark.verification

# case: (number of axes, elements per axis, p levels)
CASES = {
    "1d_e2": (1, 2, list(range(2, 21, 2))),
    "1d_e4": (1, 4, list(range(4, 15, 2))),
    "2d_e2": (2, 2, list(range(2, 17, 2))),
    "2d_e3": (2, 3, list(range(2, 17, 2))),
}
SLOW = {"1d_e2", "2d_e2", "2d_e3"}  # measured 12.9 s, 16.8 s, 18.4 s on the shared laptop
REFERENCE_ABS = 0.8  # max |u| of 1/(1 + 4x^2) - 1/5 on [-1, 1]


def _runge(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``g = 1/(1 + 4x^2) - 1/5`` (zero at +-1) and ``-g'' = (8 - 96 x^2)/(1 + 4x^2)^3``."""
    r = 1.0 + 4.0 * x**2
    return 1.0 / r - 0.2, (8.0 - 96.0 * x**2) / r**3


def _exact(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``u`` and ``f = -Lap u``: ``g(x)`` in 1D, ``g(x) sin(pi y)`` in 2D, on ``[-1, 1]^d``."""
    g, mg2 = _runge(nodes[:, 0])
    if nodes.shape[1] == 1:
        return g, mg2
    s = np.sin(np.pi * nodes[:, 1])
    return g * s, (mg2 + np.pi**2 * g) * s


def _materialize(pois: SEMPoisson) -> np.ndarray:
    op = pois.operator(jnp.float64)
    eye = jnp.eye(op.in_size(), dtype=jnp.float64)
    return np.asarray(jax.vmap(op.mv, out_axes=1)(eye))


@pytest.mark.parametrize("case", [pytest.param(c, marks=pytest.mark.slow) if c in SLOW else c for c in CASES])
def test_spectral_convergence(case):
    """Exponential convergence in p of the SEM Poisson solve for an analytic solution (Patera 1984).

    ``assert_exponential_convergence(p levels, max over dofs |u_h - u|, reference_abs = 0.8)``; the solve
    uses ``DenseLU(throw=True)``.
    """
    ndim, n_el, levels = CASES[case]
    errs = []
    for p in levels:
        mesh = SEMMesh((n_el,) * ndim, p, (-1.0,) * ndim, (1.0,) * ndim)
        u, f = _exact(np.asarray(mesh.nodes))
        got = np.asarray(SEMPoisson(mesh).solve(jnp.asarray(f), DenseLU(throw=True)))
        errs.append(float(np.max(np.abs(got - u))))
    print(f"{case}: p {levels} errs {[f'{e:.3e}' for e in errs]}")
    assert_exponential_convergence(levels, errs, reference_abs=REFERENCE_ABS, label=f"sem_poisson_{case}")


@pytest.mark.parametrize(("n_el", "p"), [(2, 4), (4, 8), (3, 12)])
def test_exact_on_degree_p(n_el, p):
    """GLL Galerkin reproduces u = (1 - x^2) q, deg u = p, at round-off (Canuto et al. 2006, section 2.2.3).

    Integrands have degree at most ``2p - 2``, so the discrete problem is exact; forward-error scale
    ``||A^-1||_inf max_i(|A||u_I| + |b|)_i`` (Higham 2002, Thm 7.4), ``n_ops = p + 1``.
    """
    mesh = SEMMesh((n_el,), p, (-1.0,), (1.0,))
    q = Polynomial(np.random.default_rng(p).standard_normal(p - 1))
    up = Polynomial([1.0, 0.0, -1.0]) * q
    x = np.asarray(mesh.nodes)[:, 0]
    u, f = up(x), -up.deriv(2)(x)
    pois = SEMPoisson(mesh)
    got = np.asarray(pois.solve(jnp.asarray(f), DenseLU(throw=True)))
    interior = ~np.asarray(mesh.boundary_mask())
    a = _materialize(pois)
    b = np.asarray(pois.load(jnp.asarray(f)))[interior]
    scale = float(np.max(np.abs(np.linalg.inv(a)).sum(axis=1)) * np.max(np.abs(a) @ np.abs(u[interior]) + np.abs(b)))
    assert up.degree() == p
    assert_roundoff(
        float(np.max(np.abs(got - u))), scale=scale, n_ops=p + 1, dtype="float64", label=f"sem_exact_e{n_el}_p{p}"
    )

"""Gauss-Lobatto-Legendre quadrature and differentiation exactness (criterion P06-C08, verification).

Laws: the ``p + 1`` point GLL rule integrates every polynomial of degree ``<= 2p - 1`` exactly and
misses ``P_p^2`` (degree ``2p``) by the discrete-norm defect ``2/p - 2/(2p + 1)`` (Canuto et al. 2006,
section 2.2.3); the collocation derivative matrix is exact on polynomials of degree ``p`` (Deville,
Fischer and Mund 2002, section 2.4). Nodes come from ``cfdlab.sem.gll`` with the Newton stopping rule
of docs/decisions/phase06-contract-amendments.md item 1. Contract: docs/design/phase-06.md section 8
P06-C08. No reference-registry key is used (every expected value is a closed form computed here).

References
----------
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- M. O. Deville, P. F. Fischer, E. H. Mund, High-Order Methods for Incompressible Fluid Flow,
  Cambridge University Press, 2002, doi:10.1017/CBO9780511546792.
"""

import numpy as np
import numpy.polynomial.legendre as npl
import pytest

from cfdlab.sem.gll import gll_differentiation_matrix, gll_nodes_weights, legendre
from cfdlab.testing.tolerances import ToleranceError, assert_roundoff

pytestmark = pytest.mark.verification

QUAD_PS = [1, 2, 3, 4, 8, 16, 32, 64]
DIFF_PS = [4, 8, 16, 32]


def _rule(p: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = gll_nodes_weights(p)
    return np.asarray(x), np.asarray(w)


def _legendre_at_nodes(m: int, p: int) -> np.ndarray:
    """``P_m`` at the ``p + 1`` GLL nodes by the module's three-term recurrence."""
    return np.asarray(legendre(m, gll_nodes_weights(p)[0]))


@pytest.mark.parametrize("p", QUAD_PS)
def test_quadrature_exact(p):
    """GLL with p + 1 points integrates every Legendre P_m, m <= 2p - 1, exactly (Canuto et al. 2006, 2.2.3).

    ``int_{-1}^{1} P_m = 2 delta_{m0}``; ``assert_roundoff(|Q - int|, scale = sum_i w_i |P_m(x_i)|, n_ops = p + 1)``.
    """
    x, w = _rule(p)
    for m in range(2 * p):
        pm = _legendre_at_nodes(m, p)
        exact = 2.0 if m == 0 else 0.0
        assert_roundoff(
            float(w @ pm) - exact,
            scale=float(w @ np.abs(pm)),
            n_ops=p + 1,
            dtype="float64",
            label=f"gll_quad_p{p}_m{m}",
        )
    assert x.shape == w.shape == (p + 1,)


@pytest.mark.parametrize("p", QUAD_PS)
def test_quadrature_degree_2p(p):
    """GLL is not exact at degree 2p: sum_i w_i P_p(x_i)^2 = 2/p, while int P_p^2 = 2/(2p + 1) (Canuto et al. 2006).

    The discrete Legendre norm at the Gauss-Lobatto points; the gap ``2(p + 1)/(p(2p + 1))`` is far above
    round-off, so the exact-integral check raises ``ToleranceError``.
    """
    _, w = _rule(p)
    pp = _legendre_at_nodes(p, p)
    q = float(w @ pp**2)
    discrete, continuous = 2.0 / p, 2.0 / (2 * p + 1)
    assert_roundoff(q - discrete, scale=discrete, n_ops=p + 1, dtype="float64", label=f"gll_norm_p{p}")
    with pytest.raises(ToleranceError):
        assert_roundoff(q - continuous, scale=discrete, n_ops=p + 1, dtype="float64", label=f"gll_norm_cont_p{p}")


@pytest.mark.parametrize("p", DIFF_PS)
def test_differentiation_exact(p):
    """The GLL derivative matrix is exact on a Legendre series of degree p (Deville, Fischer and Mund 2002, 2.4).

    Exact derivative from NumPy ``legder``; ``assert_roundoff(scale = max(|D||u|), n_ops = p + 1)``. Also
    the weights are positive and sum to 2 at round-off.
    """
    x, w = _rule(p)
    d = np.asarray(gll_differentiation_matrix(p))
    c = np.random.default_rng(p).standard_normal(p + 1)
    u = npl.legval(x, c)
    du = npl.legval(x, npl.legder(c))
    assert_roundoff(
        float(np.max(np.abs(d @ u - du))),
        scale=float(np.max(np.abs(d) @ np.abs(u))),
        n_ops=p + 1,
        dtype="float64",
        label=f"gll_diff_p{p}",
    )
    assert np.all(w > 0.0)
    assert_roundoff(float(np.sum(w)) - 2.0, scale=2.0, n_ops=p + 1, dtype="float64", label=f"gll_wsum_p{p}")

"""P07-C06: SolCx and SolKz variable-viscosity Stokes convergence orders (contract section 8).

Taylor-Hood P2-P1 (Taylor and Hood 1973) with free slip on ``structured_simplex_mesh((N, N), (0, 0), (1, 1))``
(N even, so the SolCx jump ``x = 1/2`` is a mesh line), viscosity and forcing of the derived exact solutions
``solcx_solution()`` / ``solkz_solution()`` (Zhong 1996; Duretz, May, Gerya and Tackley 2011, eqs. 36 to 40)
passed as ``params`` callables, ``SparseDirect``, pinned pressure dof and zero-mean pressure, quadrature
``n = 5``. A priori estimate (Brezzi 1974; Boffi, Brezzi and Fortin 2013): velocity ``O(h^3)`` in L2 and
``O(h^2)`` in H1 for data smooth on each side of an aligned jump; pressure ``O(h^2)`` (SolKz) and ``O(h^{1/2})``
for SolCx, whose derived pressure jumps at ``x = 1/2`` (best L2 approximation of a jump by continuous P1 on an
aligned mesh, contract open question 2). Rule 1: every expected value is derived in code; the registry leaves
``zhong1996_solcx.solcx`` and ``zhong1996_solcx.solkz`` record the definitions, ``reference()`` is never called.
"""

import itertools

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.stokes import TaylorHoodStokes
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_convergence_order
from cfdlab.verification.exact.stokes import StokesExact, solcx_solution, solkz_solution

pytestmark = [pytest.mark.verification, pytest.mark.slow]

_N_OPS = 90  # 2 max_row_nnz: the largest Taylor-Hood velocity row couples 45 unknowns (structured mesh)


def _problem(n):
    mesh = structured_simplex_mesh((n, n), (0.0, 0.0), (1.0, 1.0))
    vel = FunctionSpace(mesh, 2, components=2, quadrature_n=5)
    pre = FunctionSpace(mesh, 1, quadrature_n=5)
    return TaylorHoodStokes(vel, pre, "free_slip")


@eqx.filter_jit
def _solve_and_measure(prob, ex):
    """Solve, then return (u L2, u H1, p L2, ||div u_h||_L2) errors against the derived solution."""
    params = {"eta": ex.viscosity, "f": ex.forcing}
    sol = prob.solve(params, prob.sparse_direct(params))

    def exact(x):
        u, p, g = ex(x)
        return u, g, p

    u_l2, u_h1, p_l2 = prob.error_norms(sol, exact)
    _, grads = prob.velocity.evaluate(sol.velocity.reshape(-1))
    div = grads[..., 0, 0] + grads[..., 1, 1]
    w = prob.velocity.geometry().weights
    return u_l2, u_h1, p_l2, jnp.sqrt(jnp.sum(w * div * div))


def _exact_norms(ex: StokesExact, breaks):
    """``(||u||_L2, |u|_H1, ||p||_L2)`` by a 60 x 60 Gauss-Legendre rule per viscosity subdomain in x."""
    t, wt = np.polynomial.legendre.leggauss(60)
    u2 = h2 = p2 = 0.0
    for a, b in itertools.pairwise(breaks):
        xs, wx = (b - a) / 2 * t + (a + b) / 2, (b - a) / 2 * wt
        ys, wy = t / 2 + 0.5, wt / 2
        pts = jnp.asarray(np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1))
        w = np.outer(wx, wy)
        u, p, g = (np.asarray(v) for v in ex(pts))
        u2 += float(np.sum(w * np.sum(u * u, axis=-1)))
        h2 += float(np.sum(w * np.sum(g * g, axis=(-2, -1))))
        p2 += float(np.sum(w * p * p))
    return np.sqrt(u2), np.sqrt(h2), np.sqrt(p2)


def _orders(ex, levels, breaks, expected, label, *, div=True):
    hs, errs = [], []
    for n in levels:
        hs.append(1.0 / n)
        errs.append([float(v) for v in _solve_and_measure(_problem(n), ex)])
    e = np.asarray(errs)
    u_ref, h1_ref, p_ref = _exact_norms(ex, breaks)
    refs = (u_ref, h1_ref, p_ref, h1_ref)
    names = ("u_l2", "u_h1", "p_l2", "div")[: 4 if div else 3]
    wants = (*expected, 2.0)[: len(names)]
    print(label, "refs", refs, "errs", e.tolist())
    for j, (name, want) in enumerate(zip(names, wants, strict=True)):
        assert_convergence_order(
            hs, list(e[:, j]), expected=want, reference_abs=refs[j], label=f"{label}.{name}", n_ops_hint=_N_OPS
        )


def test_solcx_orders():
    """SolCx (``eta_ratio = 1e6``, leaf ``zhong1996_solcx.solcx``): orders 3, 2, 1/2 and div u_h at 2, N = 16..64.

    The pressure order 1/2 is the L2 approximation rate of the derived pressure jump at ``x = 1/2``.
    """
    _orders(solcx_solution(), (16, 32, 64), (0.0, 0.5, 1.0), (3.0, 2.0, 0.5), "solcx")


def test_solkz_orders():
    """SolKz (``contrast = 1e6``, leaf ``zhong1996_solcx.solkz``): orders 3, 2, 2 and div u_h at 2, N = 24..64."""
    _orders(solkz_solution(), (24, 32, 48, 64), (0.0, 1.0), (3.0, 2.0, 2.0), "solkz")


def test_solcx_isoviscous():
    """Isoviscous SolCx control (``eta_ratio = 1``, no pressure jump): Taylor-Hood orders 3, 2, 2, N = 4, 8, 16.

    Separates the jump-limited SolCx pressure rate from a solver defect (leaf ``zhong1996_solcx.solcx``).
    """
    _orders(solcx_solution(eta_ratio=1.0), (4, 8, 16), (0.0, 0.5, 1.0), (3.0, 2.0, 2.0), "solcx_iso", div=False)

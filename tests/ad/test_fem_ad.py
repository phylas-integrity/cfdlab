"""Implicit AD of the FEM solves through SparseDirect: Taylor tests (contract docs/design/phase-07.md section 6).

``PoissonProblem.solve`` and ``AdvectionDiffusionSUPG.solve`` with ``SparseDirect`` declare ``jvp`` and
``vjp_implicit`` with respect to the arrays inside the ``params`` callables and ``space.mesh.nodes``
(``jax.lax.custom_linear_solve``, implicit function theorem: ``du = A^-1 (db - dA u)``). No registry row is
involved (FEM problems are steady solvers without a registry row, docs/decisions/invariants.md "Phase 07 DG
claims"), so ``cfdlab.registry.admodes.require_ad_mode`` does not apply.

Parameters ``theta = (a, c, s)``: load ``f = a sin(pi x) sin(2 pi y) + 1``, coefficient ``kappa = 1 + c x y``
(Poisson) or velocity ``beta = (1 + c y, 0.5)`` (SUPG), node displacement ``x += s sin(pi x) sin(pi y)`` (a shape
derivative; boundary nodes do not move). ``theta0 = (1, 0.5, 0)``, direction ``(0.7, -0.4, 0.05)``, homogeneous
Dirichlet data. Taylor test: ``r0(h) = |J(theta0 + h d) - J0| = O(h)`` and ``r1(h) = |J(theta0 + h d) - J0 -
h dJ| = O(h^2)`` for ``h = h0 2^-k``, ``k = 0..4``, ``h0 = 1e-2``, with the start condition ``h0 |dJ| / r1(h0) >=
10`` asserted (the first-order term dominates the remainder at the first level).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from cfdlab.fem.poisson import PoissonProblem
from cfdlab.fem.space import FunctionSpace
from cfdlab.fem.supg import AdvectionDiffusionSUPG
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import assert_positive, assert_roundoff, assert_taylor_slopes

pytestmark = pytest.mark.ad

THETA0 = (1.0, 0.5, 0.0)
DTHETA = (0.7, -0.4, 0.05)
H0 = 1e-2
LEVELS = 5


def _space(p, n):
    return FunctionSpace(structured_simplex_mesh((n, n), (0.0, 0.0), (1.0, 1.0)), p)


def _displaced(nodes, s):
    """Return ``nodes`` with ``x += s sin(pi x) sin(pi y)`` (zero on the boundary of the unit square)."""
    bump = jnp.sin(jnp.pi * nodes[:, 0]) * jnp.sin(jnp.pi * nodes[:, 1])
    return nodes.at[:, 0].add(s * bump)


def _load(a):
    return lambda x: a * jnp.sin(jnp.pi * x[..., 0]) * jnp.sin(2.0 * jnp.pi * x[..., 1]) + 1.0


def _zero(x):
    return 0.0 * x[..., 0]


def _poisson_objective(p, n):
    prob = PoissonProblem(_space(p, n))
    nodes0 = prob.space.mesh.nodes
    n_dofs = prob.space.dofmap.n_dofs

    def J(theta):
        a, c, s = theta[0], theta[1], theta[2]
        pr = eqx.tree_at(lambda q: q.space.mesh.nodes, prob, _displaced(nodes0, s))
        params = {"kappa": lambda x: 1.0 + c * x[..., 0] * x[..., 1], "f": _load(a), "g": _zero}
        u = pr.solve(params, pr.sparse_direct(params))
        return jnp.sum(u**2) / n_dofs

    return J, int(prob._constraint.free().size)


def _supg_objective():
    prob = AdvectionDiffusionSUPG(_space(1, 16), 1e-2)
    nodes0 = prob.space.mesh.nodes
    n_free = int(prob._constraint.free().size)

    def J(theta):
        a, c, s = theta[0], theta[1], theta[2]
        pr = eqx.tree_at(lambda q: q.space.mesh.nodes, prob, _displaced(nodes0, s))

        def beta(x):
            return jnp.stack([1.0 + c * x[..., 1], 0.5 + 0.0 * x[..., 0]], axis=-1)

        params = {"beta": beta, "f": _load(a), "g": _zero}
        u = pr.solve(params, pr.sparse_direct(params))
        return jnp.sum(u**2) / n_free

    return J, n_free


def _taylor(J, n_free, label):
    """Taylor slopes 1 and 2, jvp = vjp to round-off, and the start condition ``h0 |dJ| / r1(h0) >= 10``."""
    J = jax.jit(J)
    theta0, d = jnp.asarray(THETA0), jnp.asarray(DTHETA)
    J0, dj_jvp = jax.jvp(J, (theta0,), (d,))
    dj_vjp = jnp.vdot(jax.grad(J)(theta0), d)
    assert_roundoff(
        float(dj_jvp - dj_vjp), scale=float(jnp.abs(dj_jvp)), n_ops=2 * n_free, dtype="float64", label=label
    )
    hs = [H0 / 2**k for k in range(LEVELS)]
    r0, r1 = [], []
    for h in hs:
        jh = J(theta0 + h * d)
        r0.append(float(jnp.abs(jh - J0)))
        r1.append(float(jnp.abs(jh - J0 - h * dj_jvp)))
    assert_taylor_slopes(hs, r0, r1, scale=float(jnp.abs(J0)), label=label)
    ratio = H0 * float(jnp.abs(dj_jvp)) / r1[0]
    assert_positive([ratio - 10.0], scale=10.0, label=label + ".start")


@pytest.mark.parametrize(("p", "n"), [(1, 16), (2, 8)], ids=["P1-16x16", "P2-8x8"])
def test_poisson_taylor(p, n):
    """Implicit-function-theorem derivative of J = sum u_h^2 / n_dofs (load, kappa, node shape): Taylor slopes."""
    J, n_free = _poisson_objective(p, n)
    _taylor(J, n_free, f"fem_ad.poisson:P{p}")


def test_supg_taylor():
    """SUPG P1 16 x 16, kappa = 1e-2, nonsymmetric SparseDirect: J = sum u_h^2 / n_free, Taylor slopes."""
    J, n_free = _supg_objective()
    _taylor(J, n_free, "fem_ad.supg:P1")

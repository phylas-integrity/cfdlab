"""2D advection-diffusion method of manufactured solutions at design orders 2 and 4 (criterion P01-C09).

Steady ``a . grad u - nu Laplace(u) = f`` on ``[0, 1) x [0, 1]``, periodic in x and Dirichlet in y, with
``Derivative(CentralDifference, GhostBC)`` operators, SymPy source and a dense LU solve (Roache 2002,
doi:10.1115/1.1436090; Higham 2002, Thm 9.4, doi:10.1137/1.9780898718027).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.bc.ghost import Dirichlet, GhostBC, Periodic
from cfdlab.core.field import make_field
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.derivative import Derivative
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.verification.mms import lambdify_jax, manufactured_source, solve_affine_dense

pytestmark = pytest.mark.verification

A = (1.0, 0.5)
NU = 0.1
LEVELS = (16, 24, 32, 48)
U_MAX = 3.54  # contract: max |u| of the manufactured solution

X, Y = sp.symbols("x y")
U_SYM = sp.sin(2 * sp.pi * X + sp.Rational(3, 10)) * sp.exp(sp.sin(2 * Y)) + sp.cos(3 * Y)


def _operator(u):
    return A[0] * sp.diff(u, X) + A[1] * sp.diff(u, Y) - NU * (sp.diff(u, X, 2) + sp.diff(u, Y, 2))


_U = lambdify_jax(U_SYM, (X, Y))
_F = manufactured_source(U_SYM, _operator, (X, Y))


def _datum(x, t, params):
    return _U(x)[..., None]


@functools.cache
def _solve(p, n):
    """Return ``(h, err, rmax, scale, n_unknowns)`` for the order-``p`` solve on an ``n x n`` grid."""
    g = UniformGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=3)
    bc = GhostBC(rules=((Periodic(), Periodic()), (Dirichlet(value=_datum), Dirichlet(value=_datum))), order=p)
    d1 = [Derivative(CentralDifference(order=p, axis=k), bc) for k in range(2)]
    d2 = [Derivative(CentralDifference(order=p, axis=k, derivative=2), bc) for k in range(2)]
    xc = g.coordinates("cell")
    f = _F(xc)
    u_ex = _U(xc)

    def residual(v):
        fld = make_field(v.reshape(n, n, 1), g, "cell", ("u",))
        r = (
            A[0] * d1[0](fld, 0.0, None).data[..., 0]
            + A[1] * d1[1](fld, 0.0, None).data[..., 0]
            - NU * (d2[0](fld, 0.0, None).data[..., 0] + d2[1](fld, 0.0, None).data[..., 0])
            - f
        )
        return r.reshape(-1)

    nn = n * n
    u, rmax = solve_affine_dense(residual, nn, jnp.float64)
    err = float(jnp.max(jnp.abs(u.reshape(n, n) - u_ex)))
    # LU backward-error scale: max_i (|A||u_h|)_i + max |r0|
    mat = jax.jacfwd(residual)(jnp.zeros(nn, dtype=jnp.float64))
    r0 = residual(jnp.zeros(nn, dtype=jnp.float64))
    scale = float(jnp.max(jnp.abs(mat) @ jnp.abs(u)) + jnp.max(jnp.abs(r0)))
    return float(g.spacing[0]), err, float(rmax), scale, nn


@pytest.mark.parametrize("p", [2, 4])
def test_mms2d_advection_diffusion_order(p):
    """Roache (2002) MMS: L-infinity error of the 2D advection-diffusion solve is O(h^p)."""
    res = [_solve(p, n) for n in LEVELS]
    hs = [r[0] for r in res]
    errs = [r[1] for r in res]
    assert_convergence_order(
        hs,
        errs,
        expected=float(p),
        reference_abs=U_MAX,
        label=f"fd.mms2d.advdiff.p{p}",
        n_ops_hint=LEVELS[-1] ** 2,
    )


@pytest.mark.parametrize("p", [2, 4])
def test_mms2d_solve_residual_small(p):
    """Higham (2002, Thm 9.4): the dense LU residual is at round-off (no failed solve)."""
    _, _, rmax, scale, nn = _solve(p, LEVELS[-1])
    assert_roundoff(rmax, scale=scale, n_ops=3 * nn, dtype="float64", label=f"fd.mms2d.residual.p{p}")


def test_mms2d_source_codegen_matches_sympy():
    """Roache (2002): the lambdified source equals direct SymPy evaluation of ``L(u)`` at 10 points."""
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.0, 1.0, size=(10, 2))
    f_sym = _operator(U_SYM)
    ref = np.array([float(sp.N(f_sym.subs({X: px, Y: py}), 30)) for px, py in pts])
    got = np.asarray(_F(jnp.asarray(pts)))
    assert_array_roundoff(got, ref, n_ops=50, dtype="float64", label="fd.mms2d.source_codegen")

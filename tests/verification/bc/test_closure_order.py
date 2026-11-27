"""Ghost closure design order on Poisson MMS (criterion P01-C04, contract sections 5.2, 7.1, 10).

Poisson ``u'' = f`` (1D) and ``Delta u = f`` (2D) on ``[0, 1]^D`` with cell-centered ghost closures
of design order p (Dirichlet degree p - 1, Neumann degree p), dense LU solve, L-infinity error.
Boundary sides: DD, ND (Neumann low, Dirichlet high), DN; in 2D the x sides are Dirichlet.
"""

import functools

import jax
import jax.numpy as jnp
import pytest
import sympy as sp

from cfdlab.bc.ghost import Dirichlet, GhostBC, Neumann
from cfdlab.core.field import make_field
from cfdlab.fd.central import CentralDifference
from cfdlab.fd.derivative import Derivative
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.verification.mms import lambdify_jax, manufactured_source, solve_affine_dense

pytestmark = pytest.mark.verification

X, Y = sp.symbols("x y")
LEVELS_1D = {2: (16, 32, 64, 128, 256), 4: (16, 32, 64, 128), 6: (24, 32, 40, 48, 64)}
LEVELS_2D = {2: (16, 24, 32, 48), 4: (12, 16, 24, 32, 48), 6: (12, 16, 24, 32)}
SIDES = {"DD": ("D", "D"), "ND": ("N", "D"), "DN": ("D", "N")}


def _exact(ndim):
    if ndim == 1:
        return sp.sin(2 * X + sp.Rational(1, 2)), (X,)
    return sp.sin(2 * X + sp.Rational(1, 2)) * sp.cos(Y + sp.Rational(1, 4)), (X, Y)


def _rule(kind, axis, sign, u_sym, syms):
    """Dirichlet datum u, or Neumann outward flux ``sign * du/dx_axis``, from SymPy."""
    expr = u_sym if kind == "D" else sign * sp.diff(u_sym, syms[axis])
    fn = lambdify_jax(expr, syms)

    def data(x, t, params):
        return fn(x)[..., None]

    return Dirichlet(value=data) if kind == "D" else Neumann(flux=data)


def _problem(p, ndim, label, n):
    """Return (grid, residual, exact cell values, hs) for one level."""
    u_sym, syms = _exact(ndim)
    grid = UniformGrid(shape=(n,) * ndim, lower=(0.0,) * ndim, upper=(1.0,) * ndim, halo=p // 2)
    kinds = SIDES[label]
    rules = []
    for axis in range(ndim):
        k = ("D", "D") if axis == 0 and ndim == 2 else kinds
        rules.append((_rule(k[0], axis, -1, u_sym, syms), _rule(k[1], axis, 1, u_sym, syms)))
    bc = GhostBC(rules=tuple(rules), order=p)
    ops = [Derivative(CentralDifference(order=p, axis=a, derivative=2), bc) for a in range(ndim)]
    pts = grid.coordinates("cell")
    f_vals = manufactured_source(u_sym, lambda e: sum(sp.diff(e, s, 2) for s in syms), syms)(pts)
    exact = lambdify_jax(u_sym, syms)(pts)

    def residual(v):
        fld = make_field(v.reshape((*grid.shape, 1)), grid, "cell", ("u",))
        lap = sum(op(fld, 0.0, None).data[..., 0] for op in ops)
        return (lap - f_vals).reshape(-1)

    return grid, residual, exact


@functools.cache
def _solve(p, ndim, label, n):
    """Solve one level; return (error, rmax, scale, max|u_exact|, h)."""
    grid, residual, exact = _problem(p, ndim, label, n)
    nun = n**ndim
    uh, rmax = solve_affine_dense(residual, nun, jnp.float64)
    err = float(jnp.max(jnp.abs(uh - exact.reshape(-1))))
    a = jax.jacfwd(residual)(jnp.zeros((nun,), jnp.float64))
    r0 = residual(jnp.zeros((nun,), jnp.float64))
    scale = float(jnp.max(jnp.abs(a) @ jnp.abs(uh)) + jnp.max(jnp.abs(r0)))
    return err, float(rmax), scale, float(jnp.max(jnp.abs(exact))), float(grid.spacing[0])


def _order_test(p, ndim, label, levels):
    res = [_solve(p, ndim, label, n) for n in levels]
    # Contract section 10 P01-C04: the solve residual is at round-off at every level of every case, so
    # a failed solve cannot masquerade as discretization error (Higham 2002 Thm 9.4, n_ops = 3 n^ndim).
    for n, (_, rmax, scale, _, _) in zip(levels, res, strict=True):
        assert_roundoff(
            rmax, scale=scale, n_ops=3 * n**ndim, dtype="float64", label=f"bc.closure.resid.{ndim}d.p{p}.{label}.n{n}"
        )
    errs = [r[0] for r in res]
    hs = [r[4] for r in res]
    assert_convergence_order(
        hs,
        errs,
        expected=float(p),
        reference_abs=max(r[3] for r in res),
        label=f"bc.closure.{ndim}d.p{p}.{label}",
        n_ops_hint=levels[-1] ** ndim,
    )


@pytest.mark.parametrize("label", ["DD", "ND", "DN"])
@pytest.mark.parametrize("p", [2, 4, 6])
def test_poisson_closure_order_1d(p, label):
    """Gustafsson 1975 / Svard-Nordstrom 2006: closure degrees keep L-infinity design order p on 1D Poisson MMS."""
    _order_test(p, 1, label, LEVELS_1D[p])


@pytest.mark.slow
@pytest.mark.parametrize("label", ["DD", "ND", "DN"])
@pytest.mark.parametrize("p", [2, 4, 6])
def test_poisson_closure_order_2d(p, label):
    """Gustafsson 1975 / Svard-Nordstrom 2006: closure degrees keep L-infinity design order p on 2D Poisson MMS."""
    _order_test(p, 2, label, LEVELS_2D[p])


@pytest.mark.parametrize(
    ("p", "ndim", "label"),
    [(p, 1, lab) for p in (2, 4, 6) for lab in SIDES] + [(p, 2, "ND") for p in (2, 4, 6)],
)
def test_solve_residual_small(p, ndim, label):
    """Higham 2002 Thm 9.4: dense LU backward error, max|R(u_h)| <= gamma_{3n} (|A||u_h| + |r0|), per level."""
    levels = LEVELS_1D[p] if ndim == 1 else LEVELS_2D[p][:3]
    for n in levels:
        _, rmax, scale, _, _ = _solve(p, ndim, label, n)
        assert_roundoff(
            rmax, scale=scale, n_ops=3 * n**ndim, dtype="float64", label=f"bc.closure.resid.{ndim}d.p{p}.{label}.n{n}"
        )

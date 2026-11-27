"""Brinkman penalization error against the permeability (criterion P05-C14).

Plane Poiseuille channel periodic in ``x`` (``nx = 2``), fluid ``|y| < 1``, penalized solid ``1 < |y| < 1.5``,
no-slip order-2 walls at ``|y| = 1.5``, ``nu = 1``, body force ``G = 1``, Brinkman term ``-chi u / eta``
(Angot, Bruneau and Fabrie 1999) in the implicit part of a Chorin projection step (Chorin 1968;
unpreconditioned CG, amendment 18(b)) with
``dt = BRINKMAN_DT = 1e6`` (each step is a steady solve; the flow is ``x``-independent, so the projection is the
identity on it). The no-slip solution is ``u = G (1 - y^2) / (2 nu)``. The boundary-layer analysis of the
penalized problem (derived symbolically in ``_slip``: fluid parabola plus a constant slip ``c``, solid layer
``G eta + B exp(-(|y| - 1) / sqrt(nu eta))``, continuity of ``u`` and ``u'`` at ``|y| = 1``) gives
``c = G sqrt(eta / nu) + G eta``: the fluid error is ``O(eta^(1/2))`` with leading coefficient
``G sqrt(eta / nu)``. Contract docs/design/phase-05.md section 10, P05-C14 (section 5.4). No reference-registry
key is used.

References
----------
- Angot, P., Bruneau, C.-H. and Fabrie, P. (1999). A penalization method to take into account obstacles in
  incompressible viscous flows. Numerische Mathematik 81, 497-520. doi:10.1007/s002110050401
- Chorin, A. J. (1968). Numerical solution of the Navier-Stokes equations. Math. Comp. 22, 745-762.
  doi:10.1090/S0025-5718-1968-0242392-2
"""

import math

import jax.numpy as jnp
import pytest
import sympy as sp

from cfdlab.bc.ghost import NoSlip, Periodic
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.interfaces import Case
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.brinkman import BrinkmanPenalization, mask_from_level_set
from cfdlab.incompressible.base import ConstantBodyForce
from cfdlab.incompressible.fractional_step import ChorinProjection
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_convergence_order

pytestmark = pytest.mark.verification

NY = 3072
NU = 1.0
G = 1.0
BRINKMAN_DT = 1.0e6
N_STEPS = 4
CG_RTOL = 1.0e-12  # solver configuration (section 10 module constant), not an assertion tolerance
ETAS = tuple(1.0e-2 / 4**k for k in range(5))
SLIP_LEVELS = 4  # k = 0..3: at k = 4 the grid error shows (contract section 10)


def _slip():
    """Derive the interface slip ``c(eta)`` of the penalized channel and its leading term (sympy, exact).

    Returns ``(c, leading)`` as sympy expressions in ``eta, nu, G``; asserts that both layer profiles solve their
    ODEs (fluid ``nu u'' + G = 0``, solid ``nu u'' - u / eta + G = 0``) and that ``c - leading = G eta``.
    """
    y, eta, nu, g, c, b = sp.symbols("y eta nu G c B", positive=True)
    delta = sp.sqrt(nu * eta)
    u_fluid = g * (1 - y**2) / (2 * nu) + c
    u_solid = g * eta + b * sp.exp(-(y - 1) / delta)
    assert sp.simplify(nu * sp.diff(u_fluid, y, 2) + g) == 0
    assert sp.simplify(nu * sp.diff(u_solid, y, 2) - u_solid / eta + g) == 0
    match = [(u_fluid - u_solid).subs(y, 1), sp.diff(u_fluid - u_solid, y).subs(y, 1)]
    sol = sp.solve(match, [c, b], dict=True)[0]
    slip = sp.simplify(sol[c])
    leading = sp.sqrt(eta) * sp.limit(slip / sp.sqrt(eta), eta, 0)
    assert sp.simplify(leading - g * sp.sqrt(eta / nu)) == 0
    assert sp.simplify(slip - leading - g * eta) == 0
    return slip, leading, (eta, nu, g)


def _model():
    """Channel ``[0, 2 h] x [-1.5, 1.5]`` (square cells), periodic ``x``, no-slip order-2 walls, Brinkman solid."""
    h = 3.0 / NY
    g = StaggeredGrid(shape=(2, NY), lower=(0.0, -1.5), upper=(2.0 * h, 1.5), periodic=(True, False), halo=1)
    wall = NoSlip((0.0, 0.0))
    bc = StaggeredVelocityBC(rules=((Periodic(), Periodic()), (wall, wall)), order=2)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    mask = mask_from_level_set(g, lambda x: 1.0 - jnp.abs(x[..., 1]))
    zeros = tuple(jnp.zeros_like(m) for m in mask)
    brinkman = BrinkmanPenalization(mask=mask, solid_velocity=zeros)
    model = MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=(ConstantBodyForce(), brinkman), form="skew")
    return model, zeros


def _objective(s):
    """``sum u`` (the ``Case`` objective; unused here)."""
    return jnp.sum(s[0])


def _errors():
    """Max ``|u - G (1 - y^2) / (2 nu)|`` over fluid faces after ``N_STEPS`` steps, for every ``eta`` in ``ETAS``."""
    model, zeros = _model()
    y = model.grid.coordinates("face0")[..., 1]
    fluid = jnp.abs(y) < 1.0
    exact = G * (1.0 - y**2) / (2.0 * NU)
    errs = []
    for eta in ETAS:
        solver = CG(rtol=CG_RTOL)  # amendment 18(b): no Jacobi preconditioner (single-array only)
        params = {"nu": NU, "force": (G, 0.0), "eta": eta}
        case = Case(model, ChorinProjection(implicit_solver=solver), zeros, params, BRINKMAN_DT, N_STEPS, _objective)
        u = run_case(case)[0]
        errs.append(float(jnp.max(jnp.where(fluid, jnp.abs(u - exact), 0.0))))
    return errs


@pytest.mark.slow
def test_brinkman_permeability_order():
    """Brinkman error ``O(eta^(1/2))`` with leading slip ``G sqrt(eta / nu)`` (Angot, Bruneau and Fabrie 1999).

    ``assert_convergence_order(hs = eta, errs, expected = 0.5, reference_abs = 0.5)`` on ``eta = 1e-2 / 4^k``,
    ``k = 0..4`` (``sqrt(nu eta) >= 6.4 h``); then, with the derived leading slip ``s(eta) = G sqrt(eta / nu)``,
    ``assert_convergence_order(hs = sqrt(eta), errs = |err / s - 1|, expected = 1, reference_abs = 1)`` on
    ``k = 0..3`` (the next term ``G eta / s = sqrt(nu eta)`` is first order in ``sqrt(eta)``). Contract
    (NumPy): 1.099e-1, 5.250e-2, 2.563e-2, 1.267e-2, 6.308e-3; slip defects 0.0986, 0.0500, 0.0252, 0.0133.
    """
    _, leading, (eta_s, nu_s, g_s) = _slip()
    slip_of = sp.lambdify(eta_s, leading.subs({nu_s: NU, g_s: G}))
    errs = _errors()
    assert_convergence_order(list(ETAS), errs, expected=0.5, reference_abs=0.5, label="brinkman_eta_order")
    hs = [math.sqrt(e) for e in ETAS[:SLIP_LEVELS]]
    defects = [abs(err / float(slip_of(e)) - 1.0) for err, e in zip(errs, ETAS, strict=False)][:SLIP_LEVELS]
    assert_convergence_order(hs, defects, expected=1.0, reference_abs=1.0, label="brinkman_slip_coefficient")


def test_slip_derivation():
    """Boundary-layer matching of the penalized channel: slip ``c = G sqrt(eta / nu) + G eta`` (Angot et al. 1999).

    The derivation in ``_slip`` asserts the layer ODEs and the expansion exactly; here the numeric slip at
    ``eta = 1e-2, nu = 1, G = 1`` is ``0.1 + 0.01`` evaluated from the sympy expression.
    """
    slip, _, (eta_s, nu_s, g_s) = _slip()
    assert sp.simplify(slip.subs({eta_s: sp.Rational(1, 100), nu_s: 1, g_s: 1}) - sp.Rational(11, 100)) == 0

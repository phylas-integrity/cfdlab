"""1D elastic piston against its closed-form standing mode (criterion P7F-C04).

Linear acoustics ``p_t + rho c^2 u_x = 0``, ``rho u_t + p_x = 0`` in a tube with a rigid wall at ``x = 0`` and a
spring-mounted piston of mass ``m`` and stiffness ``k`` (unit area) at ``x = L_0 + d``, coupled Dirichlet-Neumann:
``d_t = u(L_0 + d)`` and ``m d_tt + k d = p(L_0 + d)``. The fluid is ``cfdlab.fsi.ale1d.ALEAcoustics1D`` (ALE finite
volumes, central fluxes, implicit midpoint), the structure ``cfdlab.fsi.rigid.SpringMountedRigidBody`` (implicit
midpoint), the coupling ``cfdlab.fsi.stepping.PartitionedMidpoint`` with IQN-ILS (Degroote, Bathe and Vierendeels
2009). The linearized problem has the standing mode ``p = P cos(kappa x) cos(omega t)``, ``u = P / (rho c)
sin(kappa x) sin(omega t)``, ``d = -P sin(kappa L_0) / (rho c omega) cos(omega t)``, ``kappa = omega / c``, with
``omega`` a root of ``(m omega^2 - k) sin(omega L_0 / c) = rho c omega cos(omega L_0 / c)`` (Piperno, Farhat and
Larrouturou 1995). Everything is derived here (gates.md rule 1): the mode is checked in SymPy and the first root is
found by Brent's method on the SymPy frequency function. Problem: ``rho = c = L_0 = m = 1``, ``k = 10``, first mode
(``omega = 2.5293...``), ``d(0) = eps L_0`` with ``eps = 1e-6``, one period, CFL ``c dt / h <= 1/2``.

The contract is docs/design/phase-7F.md revision 2, section 8 P7F-C04, with amendments 1 to 7 of
docs/decisions/phase7F-contract-amendments.md. No reference-registry key is used.

References
----------
- Piperno, S., Farhat, C. and Larrouturou, B. (1995). Partitioned procedures for the transient solution of coupled
  aeroelastic problems Part I. Comput. Methods Appl. Mech. Engrg. 124. doi:10.1016/0045-7825(95)92707-9
- Degroote, J., Bathe, K.-J. and Vierendeels, J. (2009). Performance of a new partitioned procedure versus a
  monolithic procedure in fluid-structure interaction. Comput. Struct. 87. doi:10.1016/j.compstruc.2008.11.013
- Farhat, C., Geuzaine, P. and Grandmont, C. (2001). The discrete geometric conservation law and the nonlinear
  stability of ALE schemes for the solution of flow problems on moving grids. J. Comput. Phys. 174.
  doi:10.1006/jcph.2001.6932
"""

import functools
import math

import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import sympy as sp
from scipy.optimize import brentq

from cfdlab.fsi.ale1d import ALEAcoustics1D, linear_nodes
from cfdlab.fsi.base import FSIState
from cfdlab.fsi.closed_forms import piston_mode
from cfdlab.fsi.coupling import COUPLING_ATOL, COUPLING_MAX_ITER, COUPLING_RTOL, IQNILS
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.fsi.stepping import PartitionedFSIModel, PartitionedMidpoint, run_partitioned
from cfdlab.linalg.dense import DenseLU
from cfdlab.testing.tolerances import PLATEAU_FACTOR, assert_convergence_order, assert_positive

pytestmark = pytest.mark.verification

RHO, C, L0, MASS, STIFFNESS = 1.0, 1.0, 1.0, 1.0, 10.0
EPS = 1e-6  # d(0) / L_0: linear regime (test_piston_modeling_gap)
CFL = 0.5  # c dt / h upper bound; dt = T / ceil(T c / (CFL h)) fits a whole period
LEVELS = (8, 16, 32, 64)
GAP_LEVEL = 32

# ---------------------------------------------------------------- SymPy derivation (rule 1)

_t, _x, _w, _P, _rho, _c, _L, _m, _k = sp.symbols("t x omega P rho c L m k", positive=True)


def _piston_sympy():
    """Return the SymPy standing mode ``(p, u, d)`` and the frequency function ``G(omega)``."""
    kap = _w / _c
    p = _P * sp.cos(kap * _x) * sp.cos(_w * _t)
    u = _P / (_rho * _c) * sp.sin(kap * _x) * sp.sin(_w * _t)
    d = -_P * sp.sin(kap * _L) / (_rho * _c * _w) * sp.cos(_w * _t)
    g = (_m * _w**2 - _k) * sp.sin(_w * _L / _c) - _rho * _c * _w * sp.cos(_w * _L / _c)
    return p, u, d, g


@functools.cache
def _omega() -> float:
    """First root of ``G`` by Brent's method on the bracket ``(pi c / (2 L_0), sqrt(k / m))``.

    ``G(pi c / (2 L_0)) = m omega^2 - k < 0`` there (``(pi / 2)^2 < 10``) and ``G(sqrt(k / m)) = -rho c omega
    cos(omega L_0 / c) > 0`` (``sqrt(10)`` lies in ``(pi / 2, 3 pi / 2)``), so the bracket holds exactly one sign
    change of the first mode.
    """
    _, _, _, g = _piston_sympy()
    g_num = sp.lambdify(_w, g.subs({_m: MASS, _k: STIFFNESS, _rho: RHO, _c: C, _L: L0}), "math")
    info = np.finfo(np.float64)
    a, b = 0.5 * math.pi * C / L0, math.sqrt(STIFFNESS / MASS)
    return float(brentq(g_num, a, b, xtol=float(info.tiny), rtol=float(4.0 * info.eps)))


# ---------------------------------------------------------------- coupled runs


@functools.cache
def _piston_error(n_cells: int, eps: float) -> float:
    """Return ``|d(T) - d_exact(T)| / (eps L_0)`` after one period ``T = 2 pi / omega`` on ``n_cells`` cells."""
    omega = _omega()
    period = 2.0 * math.pi / omega
    n_steps = math.ceil(period * C / (CFL * L0 / n_cells))
    dt = period / n_steps
    # pressure amplitude with d(0) = eps L_0; mode sampled at the cell centres of the displaced mesh
    amplitude = -eps * L0 * RHO * C * omega / math.sin(omega * L0 / C)
    nodes = linear_nodes(jnp.asarray(L0 * (1.0 + eps), dtype=jnp.float64), n_cells)
    centres = 0.5 * (nodes[1:] + nodes[:-1])
    p, u, d, v = piston_mode(0.0, centres, omega=omega, amplitude=amplitude, rho=RHO, c=C, length=L0)
    s0 = FSIState(fluid=jnp.stack([p, u], axis=1), structure=(d[None], v[None]))
    model = PartitionedFSIModel(
        fluid=ALEAcoustics1D(n_cells=n_cells, length0=L0, rho=RHO, c=C, linear_solver=lx.LU()),
        structure=SpringMountedRigidBody(mass=MASS, stiffness=STIFFNESS, damping=0.0, ndim=1),
    )
    stepper = PartitionedMidpoint(
        accelerator=IQNILS(omega0=0.5, history=4),
        adjoint_solver=DenseLU(throw=False),
        rtol=COUPLING_RTOL,
        atol=COUPLING_ATOL * eps * L0,  # section 2.2: COUPLING_ATOL times the interface scale eps L_0
        max_iter=COUPLING_MAX_ITER,
    )
    final, _, sol = run_partitioned(model, stepper, s0, dt, n_steps, {})
    assert bool(jnp.all(sol.converged)), f"coupling did not converge at n = {n_cells}, eps = {eps}"
    d_exact = eps * L0 * math.cos(omega * n_steps * dt)  # = eps L_0 at t = T
    return abs(float(final.structure[0][0]) - d_exact) / (eps * L0)


# ---------------------------------------------------------------- tests


def test_frequency_equation_derivation():
    """Piston frequency equation: the standing mode is exact iff ``G(omega) = 0`` (SymPy).

    The mode solves linear acoustics, the wall condition and the kinematic condition identically, and the piston
    equation ``m d_tt + k d = p(L_0)`` reduces to ``G(omega) = 0`` (Piperno, Farhat and Larrouturou 1995).
    """
    p, u, d, g = _piston_sympy()
    assert sp.simplify(sp.diff(p, _t) + _rho * _c**2 * sp.diff(u, _x)) == 0
    assert sp.simplify(_rho * sp.diff(u, _t) + sp.diff(p, _x)) == 0
    assert sp.simplify(u.subs(_x, 0)) == 0
    assert sp.simplify(sp.diff(d, _t) - u.subs(_x, _L)) == 0
    dynamic = _m * sp.diff(d, _t, 2) + _k * d - p.subs(_x, _L)
    factor = _P * sp.cos(_w * _t) / (_rho * _c * _w)
    assert sp.simplify(dynamic - factor * g) == 0
    assert sp.simplify(factor) != 0
    # the Brent root is a root of the derived G: substitute and check the sign change brackets it
    omega = _omega()
    g_num = sp.lambdify(_w, g.subs({_m: MASS, _k: STIFFNESS, _rho: RHO, _c: C, _L: L0}), "math")
    spacing = float(np.spacing(omega))
    assert_positive([-g_num(omega - 4 * spacing) * g_num(omega + 4 * spacing)], scale=1.0, label="piston G brackets")


@pytest.mark.slow  # measured 11.1 s alone, 32.4 s with the file (loaded laptop); idle re-time at step 23
def test_piston_displacement_order():
    """Second-order convergence of the coupled ALE midpoint scheme on the piston mode.

    Error ``|d(T) - d_exact(T)| / (eps L_0)`` over ``n = 8, 16, 32, 64`` cells at fixed CFL (design order 2 in space
    and time; Farhat, Geuzaine and Grandmont 2001 DGCL, Piperno et al. 1995 piston). Prototype: 6.740e-2, 1.790e-2,
    4.203e-3, 1.049e-3.
    """
    hs = [L0 / n for n in LEVELS]
    errs = [_piston_error(n, EPS) for n in LEVELS]
    print(f"piston errors {dict(zip(LEVELS, errs, strict=True))}")
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="P7F-C04 piston displacement order")


def test_piston_modeling_gap():
    """Linearization gap: the geometric nonlinearity (mesh follows ``d``) is ``O(eps)`` and below the plateau.

    At ``n = 32`` the gap ``|e(2 eps) - e(eps)|`` is below ``1 / PLATEAU_FACTOR`` of the finest discretization error,
    so the order fit of ``test_piston_displacement_order`` measures discretization only (Piperno et al. 1995).
    """
    gap = abs(_piston_error(GAP_LEVEL, 2 * EPS) - _piston_error(GAP_LEVEL, EPS))
    finest = _piston_error(LEVELS[-1], EPS)
    print(f"piston modeling gap {gap:.3e}, finest error {finest:.3e}, ratio {finest / gap:.1f}")
    assert_positive([finest / PLATEAU_FACTOR - gap], scale=finest, label="P7F-C04 piston modeling gap")

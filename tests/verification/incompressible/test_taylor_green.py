"""Taylor-Green decay at design order 2 in space (criterion P05-C02).

Taylor-Green vortex on the periodic square ``[0, 2 pi]^2`` with ``nu = 0.1`` to ``T = 1``:
``u = sin x cos y e^{-2 nu t}``, ``v = -cos x sin y e^{-2 nu t}``, vorticity ``omega = 2 sin x sin y e^{-2 nu t}``
(Taylor and Green 1937). The error is the maximum over both velocity components at the MAC points (cell values
for the collocated PISO model, node vorticity for the vorticity-streamfunction model) at ``T``. Each method is
refined at a fixed rule for ``dt`` so that the combined space-time error is ``O(h^2)`` (contract
docs/design/phase-05.md section 10, P05-C02): MAC projection with RK4 (Harlow and Welch 1965; skew and divergence
forms of Morinishi et al. 1998), incremental pressure correction BDF2 (van Kan 1986, standard and the rotational
form of Guermond, Minev and Shen 2006), Arakawa (1966) vorticity-streamfunction with RK4, and Rhie-Chow (1983)
collocated PISO (Issa 1986) with ``dt = h/16`` plus the Q3 condition that ``dt = h/32`` agrees within
``PISO_DT_AGREEMENT`` (docs/decisions/references.md). Order assertions use
``n_ops_hint = N_steps(finest) x 4 x c`` with ``c = 40 + 4 ceil(log2 N_cells) + 8`` (section 10 order-test policy).
Chorin projection is not gated here (contract section 11 item 2). No reference-registry key is used.

References
----------
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
  Proc. R. Soc. Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous incompressible flow
  of fluid with free surface. Physics of Fluids 8, 2182-2189. doi:10.1063/1.1761178
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). Fully conservative higher order finite
  difference schemes for incompressible flow. J. Comput. Phys. 143, 90-124. doi:10.1006/jcph.1998.5962
- van Kan, J. (1986). A second-order accurate pressure-correction scheme for viscous incompressible flow.
  SIAM J. Sci. Stat. Comput. 7, 870-891. doi:10.1137/0907059
- Guermond, J. L., Minev, P. and Shen, J. (2006). An overview of projection methods for incompressible flows.
  Comput. Methods Appl. Mech. Engrg. 195, 6011-6045. doi:10.1016/j.cma.2005.10.010
- Arakawa, A. (1966). Computational design for long-term numerical integration of the equations of fluid
  motion: two-dimensional incompressible flow. Part I. J. Comput. Phys. 1, 119-143.
  doi:10.1016/0021-9991(66)90015-5
- Rhie, C. M. and Chow, W. L. (1983). Numerical study of the turbulent flow past an airfoil with trailing edge
  separation. AIAA J. 21, 1525-1532. doi:10.2514/3.8284
- Issa, R. I. (1986). Solution of the implicitly discretised fluid flow equations by operator-splitting.
  J. Comput. Phys. 62, 40-65. doi:10.1016/0021-9991(86)90099-9
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from cfdlab.core.interfaces import Case
from cfdlab.incompressible.collocated import make_collocated
from cfdlab.incompressible.convection import ConvectionForm
from cfdlab.incompressible.fractional_step import IncrementalPressureCorrection
from cfdlab.incompressible.mac_model import make_mac
from cfdlab.incompressible.piso import PISO
from cfdlab.incompressible.vorticity import make_vorticity
from cfdlab.linalg.krylov import CG, GMRES
from cfdlab.testing.invariants import run_case
from cfdlab.testing.tolerances import assert_convergence_order, assert_within_band
from cfdlab.time.explicit import RK4
from cfdlab.verification.exact.incompressible import on_faces, taylor_green

pytestmark = pytest.mark.verification

NU = 0.1
PARAMS = {"nu": NU}
T_FINAL = 1.0
LEVELS = (16, 32, 64, 128)
PISO_LEVELS = (16, 32, 64)
CG_RTOL = 1.0e-12  # IPC Helmholtz CG (solver configuration, not an assertion tolerance)
IPC_CG_ATOL = 1.0e-13  # amendment 18(a): pointwise lineax test never converges with atol 0 on Taylor-Green zeros
KRYLOV_ZERO = 0.0
CG_MAX_STEPS = 2000
PISO_GMRES_RTOL = 1.0e-13  # amendment 12: momentum GMRES rtol 1e-13, atol 0
PISO_CG_RTOL = 1.0e-13  # amendment 13: pressure CG rtol 1e-13, atol 1e-13
PISO_CG_ATOL = 1.0e-13
PISO_DT_AGREEMENT = 0.10  # Q3 condition, docs/decisions/references.md (P05-C02)
OPS_PER_RHS = 40  # section 10: dependent chain of one right-hand side before the solve


def _c(n):
    """``c = 40 + 4 ceil(log2 N_cells) + 8`` on an ``n x n`` grid (section 10 order-test policy)."""
    return OPS_PER_RHS + 4 * math.ceil(math.log2(n * n)) + 8


def _h(n):
    return 2.0 * math.pi / n


def _mac_steps(n):
    """``ceil(T / min(0.5 h, 0.3 h^2 / nu))`` (advective and viscous RK4 limits, section 11 item 2)."""
    h = _h(n)
    return math.ceil(T_FINAL / min(0.5 * h, 0.3 * h * h / NU))


def _ipc_steps(n):
    return math.ceil(T_FINAL / (0.5 * _h(n)))


def _piso_steps(n, frac):
    return math.ceil(T_FINAL / (frac * _h(n)))


def _maxdiff(a, b):
    return max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(a, b, strict=True))


def _objective(s):
    """Sum of squares of every state leaf (the ``Case`` objective; unused by these order tests)."""
    leaves = jax.tree.leaves(s)
    total = jnp.sum(leaves[0] * leaves[0])
    for x in leaves[1:]:
        total = total + jnp.sum(x * x)
    return total


def _mac_error(n, stepper, n_steps, form: ConvectionForm = "skew"):
    """Max face error of ``(u, v)`` at ``T`` from the exact Taylor-Green velocity at the MAC points."""
    m = make_mac(shape=(n, n), form=form)
    s0 = on_faces(taylor_green, m.grid, 0.0, PARAMS)
    case = Case(m, stepper, s0, PARAMS, T_FINAL / n_steps, n_steps, _objective)
    return _maxdiff(run_case(case), on_faces(taylor_green, m.grid, T_FINAL, PARAMS))


def _floor_hint(n, n_steps):
    """``n_ops_hint = N_steps(finest) x 4 x c`` (section 10 order-test policy)."""
    return n_steps * 4 * _c(n)


@pytest.mark.slow
@pytest.mark.parametrize("form", ["skew", "divergence"])
def test_tg_mac_projection(form):
    """Taylor-Green with the MAC projection model and RK4: max face error O(h^2) (Taylor and Green 1937).

    Levels n = 16, 32, 64, 128 at ``dt = T / ceil(T / min(0.5 h, 0.3 h^2 / nu))``; ``reference_abs = 1``.
    Contract (both forms identical): 2.056e-3, 5.230e-4, 1.313e-4, 3.287e-5, fit 1.989, floor 6.4e-9.
    """
    errs = [_mac_error(n, RK4(), _mac_steps(n), form) for n in LEVELS]
    assert_convergence_order(
        [_h(n) for n in LEVELS],
        errs,
        expected=2.0,
        reference_abs=1.0,
        label=f"tg_mac_{form}",
        n_ops_hint=_floor_hint(LEVELS[-1], _mac_steps(LEVELS[-1])),
    )


@pytest.mark.slow
@pytest.mark.parametrize("rotational", [False, True], ids=["standard", "rotational"])
def test_tg_ipc(rotational):
    """Taylor-Green with incremental pressure correction (BDF2, van Kan 1986) at ``dt = T / ceil(T / (h/2))``.

    Second order in time and space, so the combined error is O(h^2); CG at ``CG_RTOL`` on the periodic SPD
    Helmholtz operator (absolute tolerance per amendment 18(a)). Contract (standard and rotational identical):
    2.666e-3, 7.084e-4, 1.823e-4, 4.622e-5,
    fit 1.951, floor 1.9e-9; ``reference_abs = 1``.
    """
    stepper = IncrementalPressureCorrection(
        implicit_solver=CG(rtol=CG_RTOL, atol=IPC_CG_ATOL, max_steps=CG_MAX_STEPS), rotational=rotational
    )
    errs = [_mac_error(n, stepper, _ipc_steps(n)) for n in LEVELS]
    assert_convergence_order(
        [_h(n) for n in LEVELS],
        errs,
        expected=2.0,
        reference_abs=1.0,
        label=f"tg_ipc_{'rotational' if rotational else 'standard'}",
        n_ops_hint=_floor_hint(LEVELS[-1], _ipc_steps(LEVELS[-1])),
    )


def _vorticity_error(n):
    """Max node error of ``omega`` at ``T`` from ``2 sin x sin y e^{-2 nu T}`` (RK4, MAC step rule)."""
    m = make_vorticity(shape=(n, n))
    xy = m.grid.coordinates("node")
    w = 2.0 * jnp.sin(xy[..., 0]) * jnp.sin(xy[..., 1])
    n_steps = _mac_steps(n)
    final = run_case(Case(m, RK4(), w, PARAMS, T_FINAL / n_steps, n_steps, _objective))
    return float(jnp.max(jnp.abs(final - math.exp(-2.0 * NU * T_FINAL) * w)))


@pytest.mark.slow
def test_tg_vorticity():
    """Taylor-Green with the Arakawa (1966) vorticity-streamfunction model and RK4: vorticity error O(h^2).

    Same levels and step rule as the MAC test, ``reference_abs = max |omega| = 2``. Contract: 4.192e-3, 1.051e-3,
    2.630e-4, 6.576e-5, fit 1.998, floor 1.3e-8.
    """
    errs = [_vorticity_error(n) for n in LEVELS]
    assert_convergence_order(
        [_h(n) for n in LEVELS],
        errs,
        expected=2.0,
        reference_abs=2.0,
        label="tg_vorticity",
        n_ops_hint=_floor_hint(LEVELS[-1], _mac_steps(LEVELS[-1])),
    )


def _piso():
    return PISO(
        momentum_solver=GMRES(rtol=PISO_GMRES_RTOL, atol=KRYLOV_ZERO, max_steps=500),
        pressure_solver=CG(rtol=PISO_CG_RTOL, atol=PISO_CG_ATOL, max_steps=20000),
        n_correctors=2,
    )


def _piso_state(n):
    """Collocated model and the exact Taylor-Green state at t = 0 (cell velocity, pressure, face fluxes)."""
    m = make_collocated(shape=(n, n))
    c = m.grid.coordinates("cell")
    x, y = c[..., 0], c[..., 1]
    h = m.grid.spacing[0]
    u, v, p = taylor_green(x, y, 0.0, PARAMS)
    fe = taylor_green(x + h / 2, y, 0.0, PARAMS)[0]
    fn = taylor_green(x, y + h / 2, 0.0, PARAMS)[1]
    return m, (u, v, p, fe, fn)


def _piso_error(n, frac):
    """Max cell error of ``(u, v)`` at ``T`` with ``dt = T / ceil(T / (frac h))``."""
    m, s = _piso_state(n)
    n_steps = _piso_steps(n, frac)
    dt = T_FINAL / n_steps
    piso = _piso()
    ss = piso.init(m, s, 0.0, dt, PARAMS)

    @eqx.filter_jit
    def go(s, ss):
        def body(carry, _):
            return piso.step(m, carry[0], carry[1], 0.0, dt, PARAMS), None

        return jax.lax.scan(body, (s, ss), None, length=n_steps)[0]

    final, _ = go(s, ss)
    c = m.grid.coordinates("cell")
    u, v, _ = taylor_green(c[..., 0], c[..., 1], T_FINAL, PARAMS)
    return _maxdiff(final[:2], (u, v))


@pytest.mark.slow
def test_tg_piso():
    """Taylor-Green with collocated Rhie-Chow PISO (Issa 1986, 2 correctors) at ``dt = h/16``: error O(h^2).

    Levels n = 16, 32, 64 (``dt = h/16`` makes the declared first-order time error small against the spatial
    one); momentum GMRES and pressure CG configured by amendments 12 and 13 (module constants).
    Contract: 1.941e-3, 4.619e-4, 1.165e-4, fit 2.03, floor 7.0e-9 (163 steps at n = 64); ``reference_abs = 1``.
    """
    errs = [_piso_error(n, 1.0 / 16.0) for n in PISO_LEVELS]
    assert_convergence_order(
        [_h(n) for n in PISO_LEVELS],
        errs,
        expected=2.0,
        reference_abs=1.0,
        label="tg_piso",
        n_ops_hint=_floor_hint(PISO_LEVELS[-1], _piso_steps(PISO_LEVELS[-1], 1.0 / 16.0)),
    )


@pytest.mark.slow
@pytest.mark.parametrize("n", PISO_LEVELS)
def test_tg_piso_dt_agreement(n):
    """Q3 condition for PISO (declared time order 1): errors at ``dt = h/32`` and ``h/16`` agree within 10 percent.

    ``assert_within_band(e(h/32) / e(h/16), ref = 1, band = PISO_DT_AGREEMENT, band_kind = "proposed")``;
    contract ratios 0.946, 1.052, 1.078 at n = 16, 32, 64.
    """
    ratio = _piso_error(n, 1.0 / 32.0) / _piso_error(n, 1.0 / 16.0)
    assert_within_band(ratio, ref=1.0, band=PISO_DT_AGREEMENT, label=f"tg_piso_dt_agreement_n{n}", band_kind="proposed")

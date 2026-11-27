"""Second-order temperature convergence of the 2D Navier-Stokes row on plane Couette flow with heating (P04-C07).

Plane Couette flow (Schlichting and Gersten 2017, chapter 3, Couette flow with dissipation) between an isothermal
wall at rest (``y = 0``, ``T_0 = 1.0``) and an isothermal wall moving with ``U = 1`` (``y = H = 1``, ``T_1 = 1.1``);
``x`` periodic with 4 cells on ``[0, 1]``, ``N`` cells in ``y``; ``gamma = 1.4``, ``R = 1``, ``mu = 0.05``,
``Pr = 0.72``, so ``cp = gamma R / (gamma - 1) = 3.5``, ``k = mu cp / Pr = 0.2431``, ``Re = rho U H / mu = 20`` and
the Mach number at the moving wall is about 0.85.

Exact steady solution with constant ``mu`` and ``k``. For a flow uniform in ``x`` with ``v = 0`` the continuity
equation holds identically, the ``y``-momentum equation gives ``dp/dy = 0`` (``p`` uniform), the ``x``-momentum
equation reduces to ``d tau_xy / dy = (mu u')' = 0`` and the total-energy equation to ``d/dy (u tau_xy - q_y) =
(mu u u' + k T')' = 0``. With ``u(0) = 0``, ``u(H) = U``: ``u = U y / H``, so ``mu u u' = mu U^2 y / H^2`` and
``k T' = c - mu U^2 y / H^2``; integrating with ``T(0) = T_0`` and ``T(H) = T_1`` gives
``T(y) = T_0 + (T_1 - T_0) y / H + (mu U^2 / (2 k)) (y / H)(1 - y / H)``, a parabola whose viscous-heating rise at
mid-channel is ``mu U^2 / (8 k) = 2.571e-2``. The derivation is checked with SymPy in
``test_couette_exact_solution_derivation_compressible``; no reference-registry key is used.

Initial state: the exact profiles at the cell centres with ``p = 1``, ``rho = p / (R T)``; ``t_end = 5``,
``cfl = 0.4`` with the a-priori step rule of contract section 2.2 (``fixed_dt_case``; the viscous limit binds).
Error ``E_N = max_cells |T_num - T(y_c)|``, ``T_num = p / (rho R)``. The transient starts at ``O(h^2)`` (exact
initial profiles) and decays exponentially, so ``t = 5`` is steady to 0.1 percent of the error (contract
section 12 P04-C07).

References
----------
- Schlichting, H. and Gersten, K. (2017), Boundary-Layer Theory, 9th edition, Springer.
  doi:10.1007/978-3-662-52919-5
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab import registry
from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.bc import NoSlipWall
from cfdlab.compressible.cases import fixed_dt_case
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.compressible.problems import couette_temperature
from cfdlab.core.interfaces import SnapshotRecorder, SolverEntry
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, observed_order
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.verification
SLOW = pytest.mark.slow  # convergence runs; the symbolic derivation test stays in the fast tier

KEY = "fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3"
GAMMA = 1.4
GAS_CONSTANT = 1.0
EOS = IdealGas(GAMMA, GAS_CONSTANT)
MU = 0.05
PRANDTL = 0.72
CP = GAMMA * GAS_CONSTANT / (GAMMA - 1.0)
CONDUCTIVITY = MU * CP / PRANDTL
T_LOW = 1.0
T_HIGH = 1.1
U_WALL = 1.0
HEIGHT = 1.0
NX = 4
T_END = 5.0
CFL = 0.4
LEVELS = (8, 16, 32, 64)
STEPS = (447, 1086, 3389, 12099)  # contract section 12 P04-C07 (step rule of section 2.2)


def compressible_rows(**filters: Any) -> tuple[SolverEntry, ...]:
    """Return the ``family = "fv"`` registry rows matching ``filters`` whose key contains ``.compressible.``."""
    return tuple(e for e in registry.select(family="fv", **filters) if ".compressible." in e.metadata.key)


ROWS = {e.metadata.key: e for e in compressible_rows(equations="cns2d")}


def _rhs(solution: Any) -> Any:
    """Return the right-hand side of a single ``sympy.dsolve`` solution (an ``Equality``)."""
    assert isinstance(solution, sp.Equality), f"dsolve returned {type(solution)}"
    return solution.rhs


def _exact_temperature(y: Any) -> Any:
    """``T(y)`` of the contract (``cfdlab.compressible.problems.couette_temperature``) with this file's constants."""
    return couette_temperature(y, t_low=T_LOW, t_high=T_HIGH, mu=MU, k=CONDUCTIVITY, u_wall=U_WALL, height=HEIGHT)


def test_couette_exact_solution_derivation_compressible() -> None:
    """The Couette profiles solve the steady reduced momentum and energy equations (Schlichting and Gersten 2017).

    SymPy: ``(mu u')' = 0`` with ``u(0) = 0``, ``u(H) = U`` gives ``u = U y / H``; then ``(k T' + mu u u')' = 0`` with
    ``T(0) = T_0``, ``T(H) = T_1`` has the unique solution ``T_0 + (T_1 - T_0) y / H + (mu U^2 / (2 k)) (y / H)
    (1 - y / H)`` (checked identically in all symbols). ``problems.couette_temperature`` evaluates that formula:
    at 101 points of ``[0, H]`` with this file's constants it matches the SymPy expression to round-off
    (``assert_array_roundoff``, ``n_ops = 12``, scale ``max |T| = 1.1``). No reference key is used.
    """
    y, h, u_w, mu, k, t0, t1 = sp.symbols("y H U mu k T_0 T_1", positive=True)
    u_f, t_f = sp.Function("u"), sp.Function("T")
    u_sol = _rhs(sp.dsolve(sp.diff(mu * u_f(y).diff(y), y), u_f(y), ics={u_f(0): 0, u_f(h): u_w}))
    assert sp.simplify(u_sol - u_w * y / h) == 0
    energy = sp.diff(k * t_f(y).diff(y) + mu * u_sol * sp.diff(u_sol, y), y)
    t_sol = _rhs(sp.dsolve(energy, t_f(y), ics={t_f(0): t0, t_f(h): t1}))
    expected = t0 + (t1 - t0) * y / h + mu * u_w**2 / (2 * k) * (y / h) * (1 - y / h)
    assert sp.simplify(t_sol - expected) == 0
    subs = {h: HEIGHT, u_w: U_WALL, mu: MU, k: CONDUCTIVITY, t0: T_LOW, t1: T_HIGH}
    ys = np.linspace(0.0, HEIGHT, 101)
    ref = sp.lambdify(y, expected.subs(subs), "numpy")(ys)
    got = np.asarray(_exact_temperature(jnp.asarray(ys)))
    assert_array_roundoff(got, ref, n_ops=12, dtype="float64", label="couette:temperature formula")


def _model(n: int) -> Any:
    """Build the NS row on ``(4, n)`` cells of ``[0, 1] x [0, H]``: periodic ``x``, isothermal walls in ``y``."""
    return ROWS[KEY].factory(
        shape=(NX, n),
        lower=(0.0, 0.0),
        upper=(1.0, HEIGHT),
        rules=((Periodic(), Periodic()), (NoSlipWall((0.0, 0.0), T_LOW), NoSlipWall((U_WALL, 0.0), T_HIGH))),
        gamma=GAMMA,
        gas_constant=GAS_CONSTANT,
        mu=MU,
        prandtl=PRANDTL,
    )


@functools.cache
def _run(n: int, t_end: float) -> tuple[int, float, float, float]:
    """Advance the Couette case on ``N = n`` to ``t_end``; return ``(n_steps, T err, u err, mean p - 1)``.

    ``T err = max_cells |p / (rho R) - T(y_c)|``, ``u err = max_cells |u - U y_c / H|``.
    """
    model = _model(n)
    yc = model.scheme.grid.coordinates("cell")[..., 1]
    t_exact = _exact_temperature(yc)
    p0 = jnp.ones_like(yc)
    w0 = jnp.stack([p0 / (GAS_CONSTANT * t_exact), U_WALL * yc / HEIGHT, jnp.zeros_like(yc), p0], axis=-1)
    u0 = primitive_to_conserved(EOS, w0)
    case = fixed_dt_case(model, u0, t_end=t_end, cfl=CFL)
    run = jax.jit(
        lambda u: integrate(
            model,
            case.stepper,
            u,
            t0=0.0,
            dt=case.dt,
            n_snapshots=1,
            recorder=SnapshotRecorder((), case.n_steps),
            params=case.params,
            checkpoint_inner=False,
        )[0]
    )
    u = run(u0)
    w = np.asarray(conserved_to_primitive(EOS, u))
    assert np.all(np.isfinite(w)), f"N={n}: non-finite state"
    t_num = w[..., 3] / (w[..., 0] * GAS_CONSTANT)
    t_err = float(np.max(np.abs(t_num - np.asarray(t_exact))))
    u_err = float(np.max(np.abs(w[..., 1] - U_WALL * np.asarray(yc) / HEIGHT)))
    return case.n_steps, t_err, u_err, float(np.mean(w[..., 3]) - 1.0)


@SLOW
def test_couette_temperature_compressible() -> None:
    """Second-order max-norm temperature convergence on heated plane Couette flow (Schlichting and Gersten 2017).

    Levels N = 8, 16, 32, 64 at ``t = 5`` (steps 447, 1086, 3389, 12099 from the section 2.2 rule, checked):
    ``assert_convergence_order(hs, errs, expected = 2, reference_abs = 1.1, n_ops_hint = 12099)`` (floor
    ``1000 gamma(12099) reference_abs = 1.5e-9``). The viscous-heating rise ``mu U^2 / (8 k) = 2.571e-2`` exceeds the
    error at every level, so the test resolves the heating term. Logged, not asserted: the velocity error (its
    finest margin over the floor is only about 8), the mean-pressure shift, and the heating-rise to error ratio. No
    reference key is used.
    """
    runs = [_run(n, T_END) for n in LEVELS]
    assert tuple(r[0] for r in runs) == STEPS, f"step counts {[r[0] for r in runs]}"
    hs = [HEIGHT / n for n in LEVELS]
    t_errs, u_errs = [r[1] for r in runs], [r[2] for r in runs]
    rise = MU * U_WALL**2 / (8.0 * CONDUCTIVITY)
    for name, errs in (("velocity (logged)", u_errs), ("temperature (gated)", t_errs)):
        fit, local = observed_order(hs, errs)
        print(f"{KEY} {name}: {[f'{e:.4e}' for e in errs]}, fit {fit:.4f}, local {[f'{p:.4f}' for p in local]}")
    print(f"{KEY} mean p - 1: {[f'{r[3]:.3e}' for r in runs]}; heating rise / T err: {[rise / e for e in t_errs]}")
    assert_convergence_order(
        hs,
        t_errs,
        expected=2.0,
        reference_abs=T_HIGH,
        n_ops_hint=STEPS[-1],
        label=f"{KEY}:couette heating max temperature",
    )

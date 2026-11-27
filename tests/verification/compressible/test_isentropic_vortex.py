"""Second-order convergence of the compressible Euler rows on the isentropic vortex (criterion P04-C02).

Isentropic vortex (Shu 1998; Yee, Sandham and Djomehri 1999), an exact translating solution of the 2D Euler
equations: periodic ``[0, 10]^2``, ``gamma = 1.4``, strength ``beta = 5``, centre ``(5, 5)``, mean flow ``(1, 1)``,
``rho = p = 1`` at infinity; with ``r^2`` the squared minimum-image distance to ``(5, 5) + t (1, 1)``:
``T = 1 - (gamma - 1) beta^2 / (8 gamma pi^2) exp(1 - r^2)``, ``rho = T^(1/(gamma - 1))``, ``p = rho^gamma``,
``(u, v) = (1, 1) + beta / (2 pi) exp((1 - r^2)/2) (-dy, dx)``. The test derives with SymPy that this field is in
radial balance ``dp/dr = rho v_theta^2 / r`` and isentropic (no reference-registry key is used; every expected
value is derived here). Initial data and the exact solution at ``T = 2`` are 4 x 4 Gauss-Legendre cell averages of
the conservative variables (``cfdlab.compressible.problems.vortex_cell_averages``); ``cfl = 0.4`` with the a-priori
step rule of contract section 2.2 (``fixed_dt_case``).

Norms (contract docs/design/phase-04.md section 12 P04-C02, open question Q5; rationale in
docs/decisions/compressible.md): the primitive-variable rows are gated in the max norm of density, the
conservative-variable positivity row in the L1 norm ``h^2 sum |rho - rho_exact| / 100``; the other norm is logged.
A dimension-by-dimension finite-volume scheme with one flux per face midpoint is second order on smooth multi-D
data (Zhang, Zhang and Shu 2011), so every row expects order 2.

References
----------
- Shu, C.-W. (1998), Essentially non-oscillatory and weighted essentially non-oscillatory schemes for hyperbolic
  conservation laws, Lecture Notes in Mathematics 1697. doi:10.1007/BFb0096355
- Yee, H. C., Sandham, N. D. and Djomehri, M. J. (1999), Low-dissipative high-order shock-capturing methods using
  characteristic-based filters, Journal of Computational Physics 150, 199-238. doi:10.1006/jcph.1998.6177
- Zhang, R., Zhang, M. and Shu, C.-W. (2011), On the order of accuracy and numerical performance of two classes of
  finite volume WENO schemes, Communications in Computational Physics 9, 807-827. doi:10.4208/cicp.291109.080410s
"""

import functools
from typing import Any

import jax
import numpy as np
import pytest
import sympy as sp

from cfdlab import registry
from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.cases import fixed_dt_case
from cfdlab.compressible.eos import IdealGas
from cfdlab.compressible.problems import vortex_cell_averages
from cfdlab.core.interfaces import SnapshotRecorder, SolverEntry
from cfdlab.testing.tolerances import assert_convergence_order, observed_order
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.verification

GAMMA = 1.4
GAS_CONSTANT = 1.0
EOS = IdealGas(GAMMA, GAS_CONSTANT)
LENGTH = 10.0
T_END = 2.0
CFL = 0.4
N_GAUSS = 4
LEVELS_2D = (32, 64, 128, 256)
STEPS_2D = (87, 173, 345, 691)  # contract section 12 P04-C02 (step rule of section 2.2)
LEVELS_3D = (32, 64, 128)
STEPS_3D = (105, 209, 419)
NZ_3D = 4


def compressible_rows(**filters: Any) -> tuple[SolverEntry, ...]:
    """Return the ``family = "fv"`` registry rows matching ``filters`` whose key contains ``.compressible.``."""
    return tuple(e for e in registry.select(family="fv", **filters) if ".compressible." in e.metadata.key)


ROWS_2D = {e.metadata.key: e for e in compressible_rows(equations="euler2d")}
ROWS_3D = {e.metadata.key: e for e in compressible_rows(equations="euler3d")}


def _vortex_sympy() -> tuple[sp.Symbol, sp.Expr, sp.Expr, sp.Expr]:
    """SymPy vortex in the co-moving frame: ``(r, gamma, T(r), v_theta(r))`` with the contract formulas."""
    r, beta, gm1 = sp.symbols("r beta gamma_minus_1", positive=True)
    g = 1 + gm1
    temp = 1 - (g - 1) * beta**2 / (8 * g * sp.pi**2) * sp.exp(1 - r**2)
    v_theta = beta / (2 * sp.pi) * sp.exp((1 - r**2) / 2) * r  # |(-dy, dx)| = r
    return r, g, temp, v_theta


def test_vortex_exact_solution_derivation_compressible() -> None:
    """The isentropic vortex is an exact steady Euler solution in its co-moving frame (Shu 1998; Yee et al. 1999).

    SymPy, identically in ``r``, ``beta`` and ``gamma > 1``: (i) the swirl ``(-dy, dx) f(r)`` is divergence-free and
    has no radial component, so steady Euler reduces to the radial balance ``dp/dr = rho v_theta^2 / r``, checked
    with ``rho = T^(1/(gamma - 1))`` and ``p = rho^gamma`` through the chain rule on a positive symbol ``T``;
    (ii) ``p / rho^gamma = 1`` (isentropic) and ``p / rho = T``. Galilean invariance then makes the field translated
    with ``(1, 1)`` an exact solution. No reference key is used.
    """
    r, g, temp, v_theta = _vortex_sympy()
    x, y = sp.symbols("x y", real=True)
    f = sp.Function("f")
    swirl = (-y * f(sp.sqrt(x**2 + y**2)), x * f(sp.sqrt(x**2 + y**2)))
    assert sp.simplify(sp.diff(swirl[0], x) + sp.diff(swirl[1], y)) == 0
    assert sp.simplify(x * swirl[0] + y * swirl[1]) == 0
    ts = sp.Symbol("T", positive=True)
    rho_t = ts ** (1 / (g - 1))
    p_t = rho_t**g
    residual = sp.diff(p_t, ts) * sp.diff(temp, r) - rho_t * v_theta**2 / r
    assert sp.simplify(sp.powsimp(sp.expand(residual / rho_t), force=True)) == 0
    assert sp.simplify(p_t / rho_t**g - 1) == 0
    assert sp.simplify(sp.powsimp(p_t / rho_t, force=True) - ts) == 0


def _model(entry: SolverEntry, n: int) -> Any:
    """Row ``entry`` on the periodic box ``(n, n)`` over ``[0, 10]^2`` or ``(n, n, 4)`` over ``[0, 10]^2 x [0, 4h]``."""
    dim = entry.metadata.equations[-2:]
    shape: tuple[int, ...] = (n, n) if dim == "2d" else (n, n, NZ_3D)
    upper: tuple[float, ...] = (LENGTH, LENGTH) if dim == "2d" else (LENGTH, LENGTH, NZ_3D * LENGTH / n)
    return entry.factory(
        shape=shape,
        lower=(0.0,) * len(shape),
        upper=upper,
        rules=tuple((Periodic(), Periodic()) for _ in shape),
        gamma=GAMMA,
        gas_constant=GAS_CONSTANT,
    )


@functools.cache
def _run(key: str, n: int) -> tuple[int, float, float, float]:
    """Advance row ``key`` to ``T = 2`` on ``N = n``; return ``(n_steps, max err, L1 err, x_2 spread)`` of density.

    ``max err = max_cells |rho - rho_exact|``, ``L1 err = h^2 sum |rho - rho_exact| / 100`` (2D cell area over the
    domain area; for the 3D row the mean over the ``x_2`` layers), ``x_2 spread = max |u - u[:, :, :1]|`` (3D row,
    else 0).
    """
    entry = ROWS_2D.get(key) or ROWS_3D[key]
    model = _model(entry, n)
    grid = model.scheme.grid
    u0 = vortex_cell_averages(EOS, grid, 0.0, n_gauss=N_GAUSS)
    case = fixed_dt_case(model, u0, t_end=T_END, cfl=CFL)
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
    u = np.asarray(run(u0))
    assert np.all(np.isfinite(u)), f"{key} N={n}: non-finite state"
    exact = np.asarray(vortex_cell_averages(EOS, grid, T_END, n_gauss=N_GAUSS))
    diff = np.abs(u[..., 0] - exact[..., 0])
    h = LENGTH / n
    spread = float(np.max(np.abs(u - u[:, :, :1]))) if u.ndim == 4 else 0.0
    return case.n_steps, float(np.max(diff)), float(h * h * np.mean(np.sum(diff, axis=(0, 1))) / LENGTH**2), spread


def _log_norm(key: str, name: str, levels: tuple[int, ...], errs: list[float]) -> None:
    fit, local = observed_order([LENGTH / n for n in levels], errs)
    print(f"{key} {name} density: {[f'{e:.4e}' for e in errs]}, fit {fit:.3f}, local {[f'{p:.3f}' for p in local]}")


@pytest.mark.slow
@pytest.mark.parametrize("key", sorted(ROWS_2D))
def test_vortex_order_compressible(key: str) -> None:
    """Second-order density convergence on the isentropic vortex (Shu 1998; Zhang, Zhang and Shu 2011).

    Both ``euler2d`` rows, levels N = 32, 64, 128, 256 (steps 87, 173, 345, 691 from the section 2.2 rule, checked),
    ``assert_convergence_order(hs, errs, expected = 2, reference_abs = 1, n_ops_hint = 691)`` (floor
    ``1000 gamma(691) = 7.7e-11``). The primitive-variable row is gated in the max norm of density, the
    conservative-variable positivity row (limiter inactive) in the L1 norm; the other norm is logged (contract
    section 12 P04-C02: max-norm density order of the positivity row on smooth vortex data is not claimed, risk R3).
    No reference key is used.
    """
    variables = type(_model(ROWS_2D[key], LEVELS_2D[0])).components.variables
    runs = [_run(key, n) for n in LEVELS_2D]
    assert tuple(r[0] for r in runs) == STEPS_2D, f"{key}: step counts {[r[0] for r in runs]}"
    max_errs, l1_errs = [r[1] for r in runs], [r[2] for r in runs]
    gated, logged = ("max", "L1") if variables == "primitive" else ("L1", "max")
    norms = {"max": max_errs, "L1": l1_errs}
    _log_norm(key, f"{logged} (logged)", LEVELS_2D, norms[logged])
    _log_norm(key, f"{gated} (gated)", LEVELS_2D, norms[gated])
    assert_convergence_order(
        [LENGTH / n for n in LEVELS_2D],
        norms[gated],
        expected=2.0,
        reference_abs=1.0,
        n_ops_hint=STEPS_2D[-1],
        label=f"{key}:isentropic vortex {gated} density",
    )


@pytest.mark.slow
def test_vortex_order_3d_compressible() -> None:
    """Second-order max-norm density convergence of the ``euler3d`` row on the planar vortex (Shu 1998).

    ``(N, N, 4)`` cells over ``[0, 10]^2 x [0, 4 h]``, the vortex in the ``(x_0, x_1)`` plane and uniform along
    ``x_2``; levels N = 32, 64, 128 (steps 105, 209, 419, checked; the step rule includes the ``x_2`` term),
    ``assert_convergence_order(..., expected = 2, reference_abs = 1, n_ops_hint = 419)`` (floor 4.7e-11). The
    state stays uniform along ``x_2`` bitwise (``max |u - u[:, :, :1]| == 0``: identical columns see identical
    operations, an index-permutation property). No reference key is used.
    """
    (key,) = sorted(ROWS_3D)
    runs = [_run(key, n) for n in LEVELS_3D]
    assert tuple(r[0] for r in runs) == STEPS_3D, f"{key}: step counts {[r[0] for r in runs]}"
    assert all(r[3] == 0.0 for r in runs), f"{key}: x_2 spread {[r[3] for r in runs]}"
    _log_norm(key, "L1 (logged)", LEVELS_3D, [r[2] for r in runs])
    _log_norm(key, "max (gated)", LEVELS_3D, [r[1] for r in runs])
    assert_convergence_order(
        [LENGTH / n for n in LEVELS_3D],
        [r[1] for r in runs],
        expected=2.0,
        reference_abs=1.0,
        n_ops_hint=STEPS_3D[-1],
        label=f"{key}:isentropic vortex 3d max density",
    )

"""Double Mach reflection with the 2D Euler HLLC MUSCL row: self-convergence and golden (criterion P04-C09).

Woodward and Colella (1984) double Mach reflection with ``fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3`` on
``[0, 4] x [0, 1]``, ``gamma = 1.4``: a Mach 10 shock meets the bottom wall at ``x_0 = 1/6`` at 60 degrees to the
``x`` axis, pre-shock ``(rho, u, v, p) = (1.4, 0, 0, 1)`` (sound speed 1). The post-shock state comes from the
normal-shock (Rankine-Hugoniot) relations, ``problems.normal_shock_state``: ``rho_2 = 8``, ``p_2 = 116.5``, gas
speed 8.25 along ``(cos 30, -sin 30)``; the shock sits at ``x_s(y, t) = x_0 + y / sqrt(3) + 20 t / sqrt(3)``
(``problems.double_mach_data``). Sides: left ``StateGhost(post)``, right ``Extrapolate``, bottom ``Split(axis = 0,
at = 1/6, below = StateGhost(post), above = SlipWall())``, top ``StateGhost(exact)``. Initial data are the exact
point values at the cell centres. ``t_end = 0.2``, ``cfl = 0.4`` with the a-priori step rule of contract section
2.2 (``fixed_dt_case``), grids ``(4 n_y, n_y)`` with square cells ``h = 1 / n_y``.

No reference-registry key is used: the convergence test compares the scheme with itself on successive grids and
the golden test compares the ``n_y = 30`` run with its own stored output (pytest-regressions ``ndarrays_regression``,
tolerances from ``golden_tolerances``, the round-off bound of ``n_ops`` operations per column, Higham 2002).

References
----------
- Woodward, P. and Colella, P. (1984), The numerical simulation of two-dimensional fluid flow with strong shocks,
  Journal of Computational Physics 54, 115-173. doi:10.1016/0021-9991(84)90142-6
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapter 3.
  doi:10.1007/b79761
- Higham, N. J. (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., Lemma 3.1.
  doi:10.1137/1.9780898718027
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Extrapolate
from cfdlab.compressible.bc import SlipWall, Split, StateGhost
from cfdlab.compressible.cases import fixed_dt_case
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.compressible.problems import DMR_PRE, DMR_X0, double_mach_data
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.tolerances import ORDER_SLACK, assert_roundoff, golden_tolerances
from cfdlab.time.integrate import integrate

pytestmark = [pytest.mark.regression, pytest.mark.slow]

KEY = "fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3"
GAMMA = 1.4
GAS_CONSTANT = 1.0
EOS = IdealGas(GAMMA, GAS_CONSTANT)
T_END = 0.2
CFL = 0.4
LEVELS = (15, 30, 60, 120)
STEPS = (153, 305, 610, 1219)  # contract section 12 P04-C09 (step rule of section 2.2)
GOLDEN_LEVEL = 30
BLOCK = 6  # golden density blocks: (120, 30) cells -> (20, 5) blocks of 6 x 6
# Slip line (a contact): L1 error ~ h^(p/(p+1)) = h^(2/3) for a non-compressive second-order scheme, so successive
# differences contract by at least 2^(2/3) per halving; the exponent is lowered by the policy's order slack.
MIN_SELF_CONVERGENCE_RATIO = 2.0 ** (2.0 / 3.0 - ORDER_SLACK)


def _model(n_y: int) -> Any:
    """Build the row on ``(4 n_y, n_y)`` cells of ``[0, 4] x [0, 1]`` with the double Mach reflection sides."""
    _, left, bottom, top = double_mach_data(EOS)
    rules = (
        (StateGhost(left), Extrapolate()),
        (Split(axis=0, at=DMR_X0, below=StateGhost(bottom), above=SlipWall()), StateGhost(top)),
    )
    return registry.get(KEY).factory(
        shape=(4 * n_y, n_y),
        lower=(0.0, 0.0),
        upper=(4.0, 1.0),
        rules=rules,
        gamma=GAMMA,
        gas_constant=GAS_CONSTANT,
    )


@functools.cache
def _run(n_y: int) -> tuple[int, int, np.ndarray]:
    """Advance level ``n_y`` to ``t_end``; return ``(n_steps, ops_per_step, final conservative state)``."""
    model = _model(n_y)
    initial = double_mach_data(EOS)[0]
    u0 = primitive_to_conserved(EOS, initial(model.scheme.grid.coordinates("cell")))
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
    return case.n_steps, int(model.ops_per_step()), u


def _check_bounds(n_y: int, n_steps: int, ops: int, u: np.ndarray) -> tuple[float, float]:
    """Assert a finite state with no undershoot below the pre-shock ``rho = 1.4``, ``p = 1``; return the minima."""
    assert np.all(np.isfinite(u)), f"n_y={n_y}: non-finite state"
    w = np.asarray(conserved_to_primitive(EOS, jnp.asarray(u)))
    rho_min, p_min = float(w[..., 0].min()), float(w[..., -1].min())
    rho1, p1 = DMR_PRE
    n_ops = n_steps * ops
    assert_roundoff(
        max(0.0, rho1 - rho_min), scale=rho1, n_ops=n_ops, dtype="float64", label=f"{KEY}:dmr n_y={n_y} rho >= 1.4"
    )
    assert_roundoff(max(0.0, p1 - p_min), scale=p1, n_ops=n_ops, dtype="float64", label=f"{KEY}:dmr n_y={n_y} p >= 1")
    return rho_min, p_min


def _block_average(a: np.ndarray, k: int) -> np.ndarray:
    """Return the conservative average of ``a`` over ``k x k`` cell blocks (equal cell volumes)."""
    nx, ny = a.shape
    return a.reshape(nx // k, k, ny // k, k).mean(axis=(1, 3))


def test_double_mach_self_convergence_compressible() -> None:
    """Successive-difference self-convergence of the double Mach reflection (Woodward and Colella 1984).

    Levels ``n_y = 15, 30, 60, 120`` (steps 153, 305, 610, 1219 from the section 2.2 rule, checked). Every run is
    finite with ``rho >= 1.4`` and ``p >= 1`` up to round-off (``assert_roundoff(max(0, 1.4 - min rho), scale =
    1.4, n_ops = n_steps x ops_per_step)``, likewise for ``p``: no undershoot below the pre-shock state). Successive
    differences ``D_k = h_k^2 sum |rho_{n_k} - R rho_{n_{k+1}}|`` (``R`` the conservative ``2 x 2`` block average of
    the next finer grid) for ``n_k = 15, 30, 60`` must contract by ``D_k / D_{k+1} >= MIN_SELF_CONVERGENCE_RATIO =
    2^(2/3 - ORDER_SLACK) = 1.431``: the slowest feature is the slip line, a contact whose L1 error decays like
    ``h^(2/3)`` for a non-compressive second-order scheme (shocks like ``h``). No order is fitted (the local orders
    are pre-asymptotic). Prototype: ``D`` = 0.8931, 0.4378, 0.2763, ratios 2.040 and 1.585.
    """
    rhos = []
    for n_y, steps in zip(LEVELS, STEPS, strict=True):
        n_steps, ops, u = _run(n_y)
        assert n_steps == steps, f"n_y={n_y}: {n_steps} steps, contract {steps}"
        rho_min, p_min = _check_bounds(n_y, n_steps, ops, u)
        mass = float(np.sum(u[..., 0])) / n_y**2
        print(f"n_y={n_y}: steps {n_steps}, mass {mass:.6f}, min rho {rho_min:.6f}, min p {p_min:.6f}")
        rhos.append(u[..., 0])
    diffs = [
        float(np.sum(np.abs(rhos[k] - _block_average(rhos[k + 1], 2)))) / LEVELS[k] ** 2 for k in range(len(LEVELS) - 1)
    ]
    ratios = [diffs[k] / diffs[k + 1] for k in range(len(diffs) - 1)]
    local = [float(np.log2(r)) for r in ratios]
    print(
        f"D {[f'{d:.4f}' for d in diffs]}, ratios {[f'{r:.3f}' for r in ratios]}, local orders "
        f"{[f'{p:.3f}' for p in local]}, threshold {MIN_SELF_CONVERGENCE_RATIO:.4f}"
    )
    for k, r in enumerate(ratios):
        assert r >= MIN_SELF_CONVERGENCE_RATIO, (
            f"{KEY}:dmr D_{LEVELS[k]} / D_{LEVELS[k + 1]} = {r:.4f} < {MIN_SELF_CONVERGENCE_RATIO:.4f} (D = {diffs})"
        )


def test_double_mach_golden_compressible(ndarrays_regression: Any) -> None:
    """Golden regression of the ``n_y = 30`` double Mach reflection run (Woodward and Colella 1984).

    Columns: ``rho_blocks`` (density averaged over the ``(20, 5)`` grid of ``6 x 6`` cell blocks, 100 values),
    ``mass``, ``momentum_x``, ``momentum_y``, ``energy`` (``sum vol u_c``), ``min_rho`` and ``min_p`` (minima over
    cells). Tolerances ``golden_tolerances({column: scale}, n_ops = 305 x ops_per_step, dtype = float64)`` with
    ``ops_per_step = 3 x 7350 x 4 x 100 = 8.82e6`` (``n_ops = 2.69e9``, ``10 gamma(n_ops) = 2.99e-6``); each scale is
    the column's maximum absolute value in this run, so the tolerances follow the data, not the golden. Prototype
    scales: rho_blocks 17.09, mass 31.45, momentum_x 213.0, momentum_y 67.78, energy 2208.5, min_rho 1.4, min_p 1.0;
    measured (step 21): rho_blocks 17.09, mass 31.451, momentum_x 213.03, |momentum_y| 67.78. Stored with
    ``ndarrays_regression`` as ``_golden/test_double_mach/fields.npz`` (amendment 18: no pandas dependency).
    The golden is created only by ``scripts/regen_golden.py`` (build step G), never by hand.
    """
    n_steps, ops, u = _run(GOLDEN_LEVEL)
    assert n_steps == STEPS[LEVELS.index(GOLDEN_LEVEL)], f"n_y={GOLDEN_LEVEL}: {n_steps} steps"
    assert np.all(np.isfinite(u)), f"n_y={GOLDEN_LEVEL}: non-finite state"
    vol = 1.0 / GOLDEN_LEVEL**2
    w = np.asarray(conserved_to_primitive(EOS, jnp.asarray(u)))
    data = {
        "rho_blocks": _block_average(u[..., 0], BLOCK).ravel(),
        "mass": np.array([vol * np.sum(u[..., 0])]),
        "momentum_x": np.array([vol * np.sum(u[..., 1])]),
        "momentum_y": np.array([vol * np.sum(u[..., 2])]),
        "energy": np.array([vol * np.sum(u[..., 3])]),
        "min_rho": np.array([w[..., 0].min()]),
        "min_p": np.array([w[..., -1].min()]),
    }
    scales = {column: float(np.max(np.abs(values))) for column, values in data.items()}
    print(f"n_y={GOLDEN_LEVEL}: ops_per_step {ops}, n_ops {n_steps * ops}, scales {scales}")
    tolerances = golden_tolerances(scales, n_ops=n_steps * ops, dtype="float64")
    ndarrays_regression.check(data, basename="fields", tolerances=tolerances)

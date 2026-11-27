"""Temporal convergence orders of every Phase 02 time stepper (criterion P02-C01).

Law: a one-step (or linear multistep) method of classical order ``p`` applied with fixed step
``dt = T/N`` to a smooth non-stiff ODE has global error ``|y_N - y(T)| = O(dt^p)`` (Hairer,
Norsett and Wanner 1993, Theorem II.3.6; Hairer and Wanner 1996, section IV.6 for the implicit
and BDF methods; Ascher, Ruuth and Spiteri 1997 and Kennedy and Carpenter 2003 for the additive
IMEX methods; Cox and Matthews 2002 for the exponential methods). Each stepper integrates the
manufactured forced Riccati system ``y' = (y^2 + g(t)) + lam y`` of ``cfdlab.testing.problems``
(``lam = (-1, -3)``, ``omega = 2``, exact solution ``phi(t) = 1/2 + (1/4) sin(omega t + (0, 1))``)
to ``T = 2``, and ``assert_convergence_order`` fits the slope of ``max_j |y_j(T) - phi_j(T)|``
against ``dt`` over the per-stepper level window of the contract. Velocity Verlet is second order
on the harmonic oscillator over one period. A second test checks that ``integrate`` reproduces the
test-local step loop at the coarsest and finest level of every window.

Order-test policy (contract section 10): ``reference_abs = max |phi| = 0.75``,
``n_ops_hint = N_finest * e * c`` with ``c = 16`` (``ForcedRiccati.ops_per_step``) and ``e`` the
explicit evaluations per step plus 3 per implicit stage solve. The levels were selected by the
contract's window rule (local orders within 0.1 of design, fit within 0.06). Implicit and IMEX
steppers use ``NewtonSolver`` with dense LU at ``NEWTON_RTOL`` and ``NEWTON_ATOL``; ETD steppers use
``DiagonalLinearOperator(lam)`` with a 32-point contour of radius 1. The contract is
docs/design/phase-02.md, section 10 P02-C01. No reference-registry key is used (every expected
value is a design order or a manufactured exact solution).

References
----------
- Hairer, E., Norsett, S. P. and Wanner, G. (1993), Solving Ordinary Differential Equations I,
  2nd ed., Springer. doi:10.1007/978-3-540-78862-1
- Hairer, E. and Wanner, G. (1996), Solving Ordinary Differential Equations II, 2nd ed., Springer.
  doi:10.1007/978-3-642-05221-7
- Williamson, J. H. (1980), Low-storage Runge-Kutta schemes, Journal of Computational Physics 35,
  48-56. doi:10.1016/0021-9991(80)90033-9
- Shu, C.-W. and Osher, S. (1988), Efficient implementation of essentially non-oscillatory
  shock-capturing schemes, Journal of Computational Physics 77, 439-471.
  doi:10.1016/0021-9991(88)90177-5
- Alexander, R. (1977), Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s, SIAM Journal
  on Numerical Analysis 14, 1006-1021. doi:10.1137/0714068
- Ascher, U. M., Ruuth, S. J. and Spiteri, R. J. (1997), Implicit-explicit Runge-Kutta methods for
  time-dependent partial differential equations, Applied Numerical Mathematics 25, 151-167.
  doi:10.1016/S0168-9274(97)00056-1
- Kennedy, C. A. and Carpenter, M. H. (2003), Additive Runge-Kutta schemes for
  convection-diffusion-reaction equations, Applied Numerical Mathematics 44, 139-181.
  doi:10.1016/S0168-9274(02)00138-1
- Cox, S. M. and Matthews, P. C. (2002), Exponential time differencing for stiff systems, Journal
  of Computational Physics 176, 430-455. doi:10.1006/jcph.2002.6995
- Kassam, A.-K. and Trefethen, L. N. (2005), Fourth-order time-stepping for stiff PDEs, SIAM
  Journal on Scientific Computing 26, 1214-1233. doi:10.1137/S1064827502410633
- Swope, W. C., Andersen, H. C., Berens, P. H. and Wilson, K. R. (1982), A computer simulation
  method for the calculation of equilibrium constants for the formation of physical clusters of
  molecules, Journal of Chemical Physics 76, 637-649. doi:10.1063/1.442716
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, SnapshotRecorder
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.problems import ForcedRiccati, HarmonicOscillator
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.time.explicit import RK2, RK4, ForwardEuler, LowStorageRK3
from cfdlab.time.exponential import ETD1, ETDRK2, ETDRK3, ETDRK4, DiagonalLinearOperator, check_linear_part
from cfdlab.time.imex import IMEXARK3, IMEXARS222
from cfdlab.time.implicit import BDF2, SDIRK2, SDIRK3, BackwardEuler, CrankNicolson
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK2, SSPRK3
from cfdlab.time.symplectic import VelocityVerlet

pytestmark = pytest.mark.verification

DTYPE = "float64"
PARAMS: dict[str, Any] = {}

# ForcedRiccati order problem (section 10 P02-C01)
T_FINAL = 2.0
RICCATI = ForcedRiccati()  # lam = (-1, -3), omega = 2
REFERENCE_ABS = 0.75  # max over t and components of |phi| = 1/2 + 1/4
OPS_PER_EVAL = 16  # c = ForcedRiccati.ops_per_step

# solver configuration of the implicit and IMEX steppers (not assertion tolerances, section 2.2)
NEWTON_RTOL = 1.0e-12
NEWTON_ATOL = 1.0e-12
NEWTON_MAX_STEPS = 20

# contour configuration of the ETD steppers
ETD_N_POINTS = 32
ETD_RADIUS = 1.0
LINEAR_PART_N_OPS = 2  # lam * y and the difference

# Velocity Verlet order problem (section 10 P02-C01, test_verlet_order)
VERLET_OMEGA = 1.0
VERLET_T = 2.0 * math.pi
VERLET_LEVELS = (32, 64, 128, 256, 512)
VERLET_REFERENCE_ABS = 1.0
VERLET_OPS_PER_STEP = 8
VERLET_EXPECTED = 2.0


def _newton() -> NewtonSolver:
    """Return the contract's stage solver: Newton with dense LU at ``NEWTON_RTOL``, ``NEWTON_ATOL``, 20 steps."""
    return NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=NEWTON_MAX_STEPS,
        linear_solver=DenseLU(throw=True),
        adjoint_solver=DenseLU(throw=True),
        throw=True,
    )


def _linear() -> DiagonalLinearOperator:
    """Return ``L = diag(lam)``, the linear part ``implicit_rhs = lam y`` of ``ForcedRiccati``."""
    return DiagonalLinearOperator(jnp.asarray(RICCATI.lam, dtype=DTYPE))


@dataclasses.dataclass(frozen=True)
class OrderCase:
    """One row of the P02-C01 table: stepper factory, levels ``N`` and evaluations per step ``e``."""

    make: Callable[[], AbstractTimeStepper[Any, Any]]
    levels: tuple[int, ...]
    evals: int
    slow: bool = False
    etd: bool = False


# contract table, section 10 P02-C01 (levels and e exactly as planned)
CASES: dict[str, OrderCase] = {
    "ForwardEuler": OrderCase(ForwardEuler, (16, 32, 64, 128, 256), 1),
    "RK2": OrderCase(RK2, (16, 32, 64, 128, 256), 2),
    "RK4": OrderCase(RK4, (16, 32, 64, 128), 4),
    "SSPRK2": OrderCase(SSPRK2, (32, 64, 128, 256, 512), 2),
    "SSPRK3": OrderCase(SSPRK3, (16, 32, 64, 128, 256), 3),
    "LowStorageRK3": OrderCase(LowStorageRK3, (4, 8, 16, 32, 64), 3),
    "BackwardEuler": OrderCase(lambda: BackwardEuler(solver=_newton()), (16, 32, 64, 128, 256), 3, slow=True),
    "CrankNicolson": OrderCase(lambda: CrankNicolson(solver=_newton()), (8, 16, 32, 64, 128), 4, slow=True),
    "SDIRK2": OrderCase(lambda: SDIRK2(solver=_newton()), (8, 16, 32, 64, 128), 6, slow=True),
    "SDIRK3": OrderCase(lambda: SDIRK3(solver=_newton()), (8, 16, 32, 64, 128), 9, slow=True),
    "BDF2": OrderCase(lambda: BDF2(solver=_newton()), (64, 128, 256, 512, 1024), 3, slow=True),
    "IMEXARS222": OrderCase(lambda: IMEXARS222(solver=_newton()), (4, 8, 16, 32, 64), 9, slow=True),
    "IMEXARK3": OrderCase(lambda: IMEXARK3(solver=_newton()), (32, 64, 128, 256), 13, slow=True),
    "ETD1": OrderCase(
        lambda: ETD1(linear=_linear(), n_points=ETD_N_POINTS, radius=ETD_RADIUS), (8, 16, 32, 64, 128), 1, etd=True
    ),
    "ETDRK2": OrderCase(
        lambda: ETDRK2(linear=_linear(), n_points=ETD_N_POINTS, radius=ETD_RADIUS), (16, 32, 64, 128, 256), 2, etd=True
    ),
    "ETDRK3": OrderCase(
        lambda: ETDRK3(linear=_linear(), n_points=ETD_N_POINTS, radius=ETD_RADIUS), (8, 16, 32, 64, 128), 3, etd=True
    ),
    "ETDRK4": OrderCase(
        lambda: ETDRK4(linear=_linear(), n_points=ETD_N_POINTS, radius=ETD_RADIUS), (16, 32, 64, 128), 4, etd=True
    ),
}


def _order_params() -> list[Any]:
    """Return one pytest param per stepper, marked ``slow`` for the implicit and IMEX cases."""
    return [pytest.param(name, id=name, marks=[pytest.mark.slow] if c.slow else []) for name, c in CASES.items()]


def _loop_params() -> list[Any]:
    """Return ``(stepper, N)`` params for the coarsest and finest level of every window."""
    return [
        pytest.param(name, n, id=f"{name}-N{n}", marks=[pytest.mark.slow] if c.slow else [])
        for name, c in CASES.items()
        for n in (c.levels[0], c.levels[-1])
    ]


def _loop(
    model: AbstractModel[Any], stepper: AbstractTimeStepper[Any, Any]
) -> Callable[[Any, jax.Array, jax.Array], Any]:
    """Return a jitted ``(y0, dt, n) -> y_n``: ``stepper.init`` then ``n`` steps, ``t <- t + dt``.

    ``dt`` and ``n`` are traced (``lax.fori_loop`` with a traced bound is a forward-only while
    loop), so each stepper compiles once for all its levels. Time advances exactly as in
    ``cfdlab.time.integrate``.
    """

    @jax.jit
    def run(y0: Any, dt: jax.Array, n: jax.Array) -> Any:
        ss0 = stepper.init(model, y0, 0.0, dt, PARAMS)
        t0 = jnp.asarray(0.0, dtype=jnp.result_type(dt))

        def body(_: Any, carry: Any) -> Any:
            s, ss, t = carry
            s, ss = stepper.step(model, s, ss, t, dt, PARAMS)
            return s, ss, t + dt

        return jax.lax.fori_loop(0, n, body, (y0, ss0, t0))[0]

    return run


@functools.cache
def _riccati_loop(name: str) -> Callable[[Any, jax.Array, jax.Array], Any]:
    """Return the cached jitted loop of the named stepper on ``ForcedRiccati``."""
    return _loop(RICCATI, CASES[name].make())


def _final_state(name: str, n: int) -> jax.Array:
    """Return ``y_N`` of the named stepper on ``ForcedRiccati`` with ``dt = T/N`` from ``phi(0)``."""
    y0 = RICCATI.exact_solution(0.0)
    return _riccati_loop(name)(y0, jnp.asarray(T_FINAL / n, dtype=DTYPE), jnp.asarray(n))


def _riccati_error(name: str, n: int) -> float:
    """Return ``max_j |y_j(T) - phi_j(T)|``."""
    return float(jnp.max(jnp.abs(_final_state(name, n) - RICCATI.exact_solution(T_FINAL))))


def _n_ops(name: str, n: int) -> int:
    """Return ``N e c``, the dependent operation count of ``N`` steps of the named stepper."""
    return n * CASES[name].evals * OPS_PER_EVAL


@pytest.mark.parametrize("name", _order_params())
def test_temporal_order(name: str) -> None:
    """Global error of order ``p`` on the forced Riccati system (Hairer, Norsett and Wanner, Thm II.3.6).

    Law: ``max_j |y_j(T) - phi_j(T)| = O(dt^p)`` with ``p = stepper.order``, ``dt = T/N`` over the
    contract window; ``reference_abs = 0.75``, ``n_ops_hint = N_finest e c``.
    """
    case = CASES[name]
    errs = [_riccati_error(name, n) for n in case.levels]
    hs = [T_FINAL / n for n in case.levels]
    assert_convergence_order(
        hs,
        errs,
        expected=float(type(case.make()).order),
        reference_abs=REFERENCE_ABS,
        label=f"P02-C01 {name} on ForcedRiccati",
        dtype=DTYPE,
        n_ops_hint=_n_ops(name, case.levels[-1]),
    )


VERLET_MODEL = HarmonicOscillator(omega=VERLET_OMEGA)


@functools.cache
def _verlet_loop() -> Callable[[Any, jax.Array, jax.Array], Any]:
    """Return the cached jitted Velocity Verlet loop on the harmonic oscillator."""
    return _loop(VERLET_MODEL, VelocityVerlet())


def _verlet_state0() -> tuple[jax.Array, jax.Array]:
    """Return ``(q0, p0) = (1, 0)`` as float64 arrays of shape ``(1,)``."""
    return (jnp.ones((1,), dtype=DTYPE), jnp.zeros((1,), dtype=DTYPE))


def _verlet_final(n: int) -> tuple[jax.Array, jax.Array]:
    """Return ``(q, p)`` after ``N`` Verlet steps of ``dt = 2 pi/N``."""
    return _verlet_loop()(_verlet_state0(), jnp.asarray(VERLET_T / n, dtype=DTYPE), jnp.asarray(n))


def test_verlet_order() -> None:
    """Velocity Verlet is second order (Swope et al. 1982; Hairer, Lubich and Wanner 2006).

    Law: on ``q' = p``, ``p' = -q`` from ``(1, 0)`` over ``T = 2 pi`` the error
    ``max(|q - cos T|, |p + sin T|)`` is ``O(dt^2)``; ``reference_abs = 1``,
    ``n_ops_hint = 8 N_finest``.
    """
    errs = []
    for n in VERLET_LEVELS:
        q, p = _verlet_final(n)
        errs.append(max(float(jnp.abs(q[0] - math.cos(VERLET_T))), float(jnp.abs(p[0] + math.sin(VERLET_T)))))
    assert_convergence_order(
        [VERLET_T / n for n in VERLET_LEVELS],
        errs,
        expected=VERLET_EXPECTED,
        reference_abs=VERLET_REFERENCE_ABS,
        label="P02-C01 VelocityVerlet on HarmonicOscillator",
        dtype=DTYPE,
        n_ops_hint=VERLET_OPS_PER_STEP * VERLET_LEVELS[-1],
    )


def _integrate_final(
    model: AbstractModel[Any], stepper: AbstractTimeStepper[Any, Any], y0: Any, dt: float, n: int
) -> Any:
    """Return the final state of ``integrate`` with one snapshot of ``N`` steps and no observables."""

    @jax.jit
    def run(y: Any, h: jax.Array) -> Any:
        s, _ = integrate(
            model, stepper, y, t0=0.0, dt=h, n_snapshots=1, recorder=SnapshotRecorder((), every=n), params=PARAMS
        )
        return s

    return run(y0, jnp.asarray(dt, dtype=DTYPE))


@pytest.mark.parametrize(("name", "n"), _loop_params())
def test_integrate_matches_loop(name: str, n: int) -> None:
    """``integrate`` equals the explicit step loop (same steps, same ``t + dt`` time update).

    Law: ``integrate`` with ``n_snapshots = 1``, ``every = N`` composes the same ``N`` steps as the
    test loop, so the final states agree to round-off (``n_ops = N e c``, scale ``max |y_N|``).
    ETD cases also check ``implicit_rhs(y) = L y`` at round-off (``check_linear_part``,
    ``scale = max |lam| max |y|``, ``n_ops = 2``) at ``phi(0)`` and at ``y_N``.
    """
    case = CASES[name]
    y0 = RICCATI.exact_solution(0.0)
    loop = _final_state(name, n)
    via_integrate = _integrate_final(RICCATI, case.make(), y0, T_FINAL / n, n)
    assert_array_roundoff(via_integrate, loop, n_ops=_n_ops(name, n), dtype=DTYPE, label=f"{name} integrate N={n}")
    if case.etd:
        lam_max = float(np.max(np.abs(np.asarray(RICCATI.lam))))
        for y, t in ((y0, 0.0), (loop, T_FINAL)):
            defect = float(check_linear_part(RICCATI, _linear(), y, t, PARAMS))
            assert_roundoff(
                defect,
                scale=lam_max * float(jnp.max(jnp.abs(y))),
                n_ops=LINEAR_PART_N_OPS,
                dtype=DTYPE,
                label=f"{name} check_linear_part t={t}",
            )


@pytest.mark.parametrize("n", [VERLET_LEVELS[0], VERLET_LEVELS[-1]])
def test_integrate_matches_loop_verlet(n: int) -> None:
    """``integrate`` equals the explicit Velocity Verlet loop at the coarsest and finest level.

    Law: same ``N`` steps composed by ``lax.scan`` and by ``lax.fori_loop``; round-off with
    ``n_ops = 8 N`` and scale ``max |(q, p)|``, per component.
    """
    loop = _verlet_final(n)
    via_integrate = _integrate_final(VERLET_MODEL, VelocityVerlet(), _verlet_state0(), VERLET_T / n, n)
    for k, label in enumerate(("q", "p")):
        assert_array_roundoff(
            via_integrate[k],
            loop[k],
            n_ops=VERLET_OPS_PER_STEP * n,
            dtype=DTYPE,
            label=f"Verlet integrate {label} N={n}",
        )

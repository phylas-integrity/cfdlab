"""Second-order dispersion error of the 2D Euler HLLC MUSCL row on a linear acoustic wave (criterion P04-C06).

Linear acoustics of ``fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3`` around ``rho0 = 1``, ``c0 = 1``,
``p0 = rho0 c0^2 / gamma``, ``gamma = 1.4``, periodic. A right-going plane simple wave ``p' = eps sin(2 pi k . x)``,
``rho' = p' / c0^2``, ``v' = p' / (rho0 c0) k / |k|`` with ``eps = 1e-6`` (linear regime; the nonlinear phase shift
is ``O(eps^2)``) is an exact solution of the linearized Euler equations travelling along ``k`` at ``c0``. Initial
cell averages are the exact cell averages of the sinusoid applied to the primitive perturbations
(``cfdlab.compressible.problems.acoustic_plane_wave``); ``cfl = 0.4`` with the a-priori step rule of contract
section 2.2 (``fixed_dt_case``), final time ``T = 1 / |k|`` (one period).

The measured speed comes from the phase of the fundamental Fourier coefficient
``a(t) = sum_i p'_i exp(-2 pi i k . x_i)`` over the cell centres ``x_i``: ``c_num = c0 - arg(a(T) / a(0)) /
(2 pi |k| T)``, error ``E = |c_num - c0|``, the dispersion error of the scheme in the modified-wavenumber view
(Tam and Webb 1993), which vanishes at the design order 2 of a dimension-by-dimension MUSCL finite-volume scheme
on smooth data (van Leer 1979). N = 32 is excluded from both fits (contract section 12 P04-C06): pre-asymptotic,
because the van Leer limiter clips the slope at the extrema of the sinusoid in a fixed number of cells per
wavelength. No reference-registry key is used: the exact speed ``c0`` is set by the initial data.

References
----------
- Tam, C. K. W. and Webb, J. C. (1993), Dispersion-relation-preserving finite difference schemes for computational
  acoustics, Journal of Computational Physics 107, 262-281. doi:10.1006/jcph.1993.1142
- van Leer, B. (1979), Towards the ultimate conservative difference scheme. V. A second-order sequel to Godunov's
  method, Journal of Computational Physics 32, 101-136. doi:10.1016/0021-9991(79)90145-1
"""

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.bc.ghost import Periodic
from cfdlab.compressible.cases import fixed_dt_case
from cfdlab.compressible.eos import IdealGas, conserved_to_primitive
from cfdlab.compressible.problems import acoustic_plane_wave
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.tolerances import assert_convergence_order, observed_order
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.verification
SLOW = pytest.mark.slow  # convergence runs; the symbolic derivation test stays in the fast tier

KEY = "fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3"
GAMMA = 1.4
GAS_CONSTANT = 1.0
EOS = IdealGas(GAMMA, GAS_CONSTANT)
RHO0 = 1.0
C0 = 1.0
P0 = RHO0 * C0**2 / GAMMA
EPS = 1e-6
CFL = 0.4
STRIP_CELLS = 4
LEVELS_X = (64, 128, 256, 512)
STEPS_X = (321, 641, 1281, 2561)  # contract section 12 P04-C06 (step rule of section 2.2)
LEVELS_DIAG = (64, 128, 256)
STEPS_DIAG = (227, 453, 906)

_RESULTS: dict[tuple[tuple[int, int], int], tuple[int, float, float, float]] = {}


def _model(k: tuple[int, int], n: int) -> Any:
    """Build the row: ``(n, 4)`` cells on ``[0, 1] x [0, 4 / n]`` if ``k = (1, 0)``, else ``(n, n)`` on ``[0, 1]^2``."""
    shape = (n, STRIP_CELLS) if k[1] == 0 else (n, n)
    upper = (1.0, STRIP_CELLS / n) if k[1] == 0 else (1.0, 1.0)
    return registry.get(KEY).factory(
        shape=shape,
        lower=(0.0, 0.0),
        upper=upper,
        rules=((Periodic(), Periodic()), (Periodic(), Periodic())),
        gamma=GAMMA,
        gas_constant=GAS_CONSTANT,
    )


def _fundamental(u: np.ndarray, k: tuple[int, int], n: int) -> complex:
    """Return ``a = sum_i p'_i exp(-2 pi i k . x_i)`` over the cell centres ``x_i = (i + 1/2) h`` (``h = 1 / n``)."""
    p = np.asarray(conserved_to_primitive(EOS, jnp.asarray(u)))[..., -1] - P0
    x0 = (np.arange(u.shape[0]) + 0.5) / n
    x1 = (np.arange(u.shape[1]) + 0.5) / n
    phase = 2.0 * math.pi * (k[0] * x0[:, None] + k[1] * x1[None, :])
    return complex(np.sum(p * np.exp(-1j * phase)))


@functools.cache
def _run(k: tuple[int, int], n: int) -> tuple[int, float, float, float]:
    """Advance the wave one period on level ``n``; return ``(n_steps, E, c_num - c0, |a(T)| / |a(0)|)``."""
    model = _model(k, n)
    kn = math.hypot(*k)
    t_end = 1.0 / kn
    u0 = acoustic_plane_wave(EOS, model.scheme.grid, k=(float(k[0]), float(k[1])), amplitude=EPS, rho0=RHO0, c0=C0)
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
    u = np.asarray(run(u0))
    assert np.all(np.isfinite(u)), f"k={k} N={n}: non-finite state"
    a0, a1 = _fundamental(np.asarray(u0), k, n), _fundamental(u, k, n)
    shift = float(np.angle(a1 / a0))
    c_num = C0 - shift / (2.0 * math.pi * kn * t_end)
    out = (case.n_steps, abs(c_num - C0), c_num - C0, abs(a1) / abs(a0))
    _RESULTS[(k, n)] = out
    return out


def _check_order(k: tuple[int, int], levels: tuple[int, ...], steps: tuple[int, ...], label: str) -> list[float]:
    runs = [_run(k, n) for n in levels]
    assert tuple(r[0] for r in runs) == steps, f"{label}: step counts {[r[0] for r in runs]}"
    errs = [r[1] for r in runs]
    hs = [1.0 / n for n in levels]
    fit, local = observed_order(hs, errs)
    print(
        f"{label}: E {[f'{e:.4e}' for e in errs]}, fit {fit:.3f}, local {[f'{p:.3f}' for p in local]}, "
        f"c_num - c0 {[f'{r[2]:.4e}' for r in runs]}, amplitude ratio {[f'{r[3]:.6f}' for r in runs]}"
    )
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=1.0, n_ops_hint=steps[-1], label=f"{KEY}:acoustic speed {label}"
    )
    return errs


@SLOW
def test_acoustic_speed_x_compressible() -> None:
    """Second-order acoustic dispersion error along an axis (Tam and Webb 1993, modified wavenumber).

    ``k = (1, 0)`` on the strip ``[0, 1] x [0, 4 / N]`` with ``(N, 4)`` square cells, levels N = 64, 128, 256, 512
    (steps 321, 641, 1281, 2561 from the section 2.2 rule, checked), one period ``T = 1``:
    ``assert_convergence_order(hs, errs, expected = 2, reference_abs = 1, n_ops_hint = 2561)`` on the speed error
    ``|c_num - c0|`` (floor 2.8e-10). The sign of ``c_num - c0`` and the amplitude ratio ``|a(T)| / |a(0)|`` are
    logged, not asserted. No reference key is used.
    """
    _check_order((1, 0), LEVELS_X, STEPS_X, "axis k=(1,0)")


@SLOW
def test_acoustic_speed_diagonal_compressible() -> None:
    """Second-order acoustic dispersion error along the diagonal (Tam and Webb 1993, modified wavenumber).

    ``k = (1, 1)`` on the unit square with ``(N, N)`` cells, levels N = 64, 128, 256 (steps 227, 453, 906, checked),
    one period ``T = 1 / sqrt(2)``: ``assert_convergence_order(..., expected = 2, reference_abs = 1, n_ops_hint =
    906)`` (floor 1.0e-10). The ratio of the diagonal to the axis error at equal N (near-isotropy of the
    dimension-by-dimension scheme for this mode) is logged when the axis levels ran in the same process, not
    asserted. No reference key is used.
    """
    errs = _check_order((1, 1), LEVELS_DIAG, STEPS_DIAG, "diagonal k=(1,1)")
    for n, e in zip(LEVELS_DIAG, errs, strict=True):
        axis = _RESULTS.get(((1, 0), n))
        if axis is not None:
            print(f"N={n}: diagonal / axis error {e / axis[1]:.4f}")


# Amendment 17: amplitude (dissipation) order 3, derived below, and its first-order negative control.
# Warming, R. F. and Hyett, B. J. (1974), The modified equation approach to the stability and accuracy analysis of
# finite-difference methods, Journal of Computational Physics 14, 159-179. doi:10.1016/0021-9991(74)90011-4

import equinox as eqx  # noqa: E402
import sympy as sp  # noqa: E402
from jaxtyping import Array, Float  # noqa: E402

from cfdlab.fv.reconstruction.limiters import AbstractLimiter  # noqa: E402
from cfdlab.testing.tolerances import ToleranceError  # noqa: E402

AMPLITUDE_ORDER = 3  # leading dissipative power of the symbol minus one, derived in the test below


def _fromm_symbol() -> tuple[sp.Symbol, sp.Expr]:
    """Symbol ``lambda(theta)`` of ``-h d/dx`` for unlimited MUSCL kappa = 0 (Fromm) with the upwind flux.

    ``u_t + u_x = 0``, ``F_{i+1/2} = u_i + s_i / 2``, ``s_i = (u_{i+1} - u_{i-1}) / 2``; for ``u_j = exp(i j theta)``
    ``h du_i/dt = lambda(theta) u_i`` with ``lambda = -(1 - exp(-i theta)) (1 + (exp(i theta) - exp(-i theta)) / 4)``;
    the exact symbol is ``-i theta``.
    """
    theta = sp.Symbol("theta", real=True)
    e = sp.exp(sp.I * theta)
    return theta, -(1 - 1 / e) * (1 + (e - 1 / e) / 4)


def _leading_power(expr: sp.Expr, theta: sp.Symbol, order: int = 8) -> tuple[int, sp.Expr]:
    """Return ``(p, c)`` of the leading term ``c theta^p`` of the Taylor series of ``expr`` at 0."""
    series = sp.expand(sp.series(expr, theta, 0, order).removeO())
    poly = sp.Poly(series, theta)
    p = min(m[0] for m in poly.monoms())
    return p, poly.coeff_monomial(theta**p)


def test_fromm_modified_wavenumber_derivation() -> None:
    """Modified wavenumber of the Fromm (MUSCL kappa = 0) upwind operator (Warming and Hyett 1974; van Leer 1979).

    SymPy expansion in ``theta = k h`` of the symbol ``lambda(theta)`` of ``-h d/dx`` (exact: ``-i theta``): the
    real, dissipative part has leading term ``-theta^4 / 8`` (negative: damping), the dispersive defect
    ``Im(lambda) + theta`` has leading term ``-theta^3 / 12`` (modified wavenumber ``theta + theta^3 / 12``, so the
    semi-discrete wave runs fast, ``c_num / c0 = 1 + theta^2 / 12``, as measured). For a fixed wave advected over
    a fixed time ``T`` the amplitude error is ``c T |Re lambda| / h = O(h^3)`` and the phase-speed error ``O(h^2)``,
    which fixes ``AMPLITUDE_ORDER = 3`` and the speed order 2 of the tests in this file. The Euler system decouples into
    such advections along its characteristic fields in the linear regime; SSPRK3's own amplitude error per unit time
    is ``O(dt^3)`` (its stability polynomial matches ``exp`` through ``z^3``), the same order at fixed CFL.
    No reference key is used.
    """
    theta, lam = _fromm_symbol()
    re_part = sp.simplify(sp.re(sp.expand_complex(lam)))
    im_part = sp.simplify(sp.im(sp.expand_complex(lam)))
    p_re, c_re = _leading_power(re_part, theta)
    p_im, c_im = _leading_power(im_part + theta, theta)
    assert (p_re, c_re) == (4, sp.Rational(-1, 8))
    assert (p_im, c_im) == (3, sp.Rational(-1, 12))
    assert p_re - 1 == AMPLITUDE_ORDER
    assert p_im - 1 == 2


class _ZeroSlope(AbstractLimiter):
    """Test-local first-order break: zero slope everywhere (MUSCL reduces to piecewise-constant Godunov)."""

    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        return 0.0 * r

    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        return 0.0 * a


@functools.cache
def _amplitude_error_broken(n: int) -> float:
    """``1 - |a(T)| / |a(0)|`` on axis level ``n`` with the row's limiter replaced by ``_ZeroSlope`` (eqx.tree_at)."""
    model = eqx.tree_at(lambda m: m.scheme.reconstruction.limiter, _model((1, 0), n), _ZeroSlope())
    u0 = acoustic_plane_wave(EOS, model.scheme.grid, k=(1.0, 0.0), amplitude=EPS, rho0=RHO0, c0=C0)
    case = fixed_dt_case(model, u0, t_end=1.0, cfl=CFL)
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
    assert np.all(np.isfinite(u)), f"broken N={n}: non-finite state"
    return 1.0 - abs(_fundamental(u, (1, 0), n)) / abs(_fundamental(np.asarray(u0), (1, 0), n))


def _assert_amplitude_order(errs: list[float], label: str) -> None:
    hs = [1.0 / n for n in LEVELS_X]
    fit, local = observed_order(hs, errs)
    print(f"{label}: amplitude error {[f'{e:.4e}' for e in errs]}, fit {fit:.3f}, local {[f'{p:.3f}' for p in local]}")
    assert_convergence_order(
        hs, errs, expected=float(AMPLITUDE_ORDER), reference_abs=1.0, n_ops_hint=STEPS_X[-1], label=label
    )


@SLOW
def test_acoustic_amplitude_x_compressible() -> None:
    """Third-order acoustic amplitude (dissipation) error along an axis (Warming and Hyett 1974, modified equation).

    The axis case of ``test_acoustic_speed_x_compressible`` (N = 64, 128, 256, 512, one period):
    ``e(N) = 1 - |a(T)| / |a(0)|``, ``assert_convergence_order(hs, e, expected = 3, reference_abs = 1, n_ops_hint =
    2561)`` (floor 2.8e-10); the expected order is the one derived in ``test_fromm_modified_wavenumber_derivation``
    (contract amendment 17). No reference key is used.
    """
    _assert_amplitude_order([1.0 - _run((1, 0), n)[3] for n in LEVELS_X], f"{KEY}:acoustic amplitude axis")


@SLOW
def test_first_order_break_fails_amplitude_order_compressible() -> None:
    """Negative control: a first-order (zero-slope) reconstruction fails the third-order amplitude assertion.

    Godunov's first-order upwind symbol has real part ``cos(theta) - 1 = -theta^2 / 2 + ...``, an ``O(h)``
    amplitude error (Warming and Hyett 1974); the same row with its limiter replaced test-locally by a zero slope
    (``eqx.tree_at``) must make the assertion of ``test_acoustic_amplitude_x_compressible`` raise
    ``ToleranceError`` (contract amendment 17). No reference key is used.
    """
    errs = [_amplitude_error_broken(n) for n in LEVELS_X]
    with pytest.raises(ToleranceError, match="observed order"):
        _assert_amplitude_order(errs, f"{KEY}:acoustic amplitude axis, zero-slope break")

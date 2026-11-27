"""Von Neumann amplification of the linear upwind finite-volume schemes (criterion P03-C08).

For a linear, translation-invariant scheme on a periodic grid every Fourier mode ``exp(i k x)`` is an eigenvector,
so one SSPRK3 step multiplies it by ``G = R(-nu sigma(theta))`` exactly (Charney, Fjortoft and von Neumann 1950),
where ``theta = k h``, ``nu = a dt / h``, ``R(z) = 1 + z + z^2/2 + z^3/6`` is the SSPRK3 stability function and
``sigma(theta) = (1 - exp(-i theta)) P(theta)``, ``P(theta) = sum_k c_k exp(i k theta)``, is the symbol of the
semi-discrete operator built from the face coefficients ``c_k`` of ``UpwindLinear``. The measured factor
``g = fft(u_50)[m] / fft(u_0)[m]`` must equal ``G^50`` to round-off, in complex value, amplitude and phase.

Subjects: ``UpwindLinear(1, 3, 5)`` with ``LinearAdvection(1.0)`` and Rusanov (upwind for ``a > 0``) on 64
periodic cells, 50 SSPRK3 steps through ``integrate``. WENO and limited MUSCL are nonlinear and are not subjects.
The contract is docs/design/phase-03.md, section 10 P03-C08. No reference-registry key is used: the prediction is
derived (SymPy for the closed forms).

References
----------
- Charney, J. G., Fjortoft, R. and von Neumann, J. (1950), Numerical integration of the barotropic vorticity
  equation, Tellus 2, 237-254. doi:10.3402/tellusa.v2i4.8607
- Shu, C.-W. and Osher, S. (1988), Efficient implementation of essentially non-oscillatory shock-capturing
  schemes, Journal of Computational Physics 77, 439-471. doi:10.1016/0021-9991(88)90177-5
"""

import functools
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.core.interfaces import AbstractModel, SnapshotRecorder, SolverMetadata
from cfdlab.fv.laws import LinearAdvection
from cfdlab.fv.reconstruction.linear import UpwindLinear
from cfdlab.fv.riemann.fluxes import Rusanov
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3
from cfdlab.time.tableaus import SSPRK3_TABLEAU, stability_function

pytestmark = pytest.mark.verification

N_CELLS = 64
N_STEPS = 50
WIND = 1.0
ORDERS = (1, 3, 5)
MODES = (1, 4, 8)
CFLS = (0.5, 0.9)
DTYPE = "float64"
THETA = sp.symbols("theta", real=True)


class _LocalUpwindAdvection(AbstractModel[Any]):
    """Test-local ``UpwindLinear`` plus Rusanov model of ``u_t + u_x = 0`` over ``FiniteVolume1D`` (no registry row)."""

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="local.advection1d.rusanov.upwind_linear.ssprk3",
        family="fv",
        equations="advection1d",
        ad_modes=frozenset({"jvp"}),
        space_order=1,
        time_order=3,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )
    scheme: FiniteVolume1D

    def explicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Any) -> Any:
        return self.scheme.h / self.scheme.max_wave_speed(s)

    def conserved_totals(self, s: Any) -> Any:
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        return self.scheme.ops_per_step()


def _model(order: int) -> _LocalUpwindAdvection:
    """Return ``LinearAdvection(1)``, ``UpwindLinear(order)``, Rusanov, conservative variables, 64 periodic cells."""
    rec = UpwindLinear(order)
    scheme = FiniteVolume1D(
        law=LinearAdvection(WIND),
        reconstruction=rec,
        flux=Rusanov(),
        grid=UniformGrid(shape=(N_CELLS,), lower=(0.0,), upper=(1.0,), halo=rec.halo),
        bc=GhostBC(rules=((Periodic(), Periodic()),), order=2),
        variables="conservative",
    )
    return _LocalUpwindAdvection(scheme=scheme)


@functools.cache
def _runner(order: int, cfl: float) -> Any:
    """Return a jitted ``u0 -> u_50`` of SSPRK3 with ``dt = cfl h / a`` (one compile per ``(order, cfl)``)."""
    model = _model(order)
    dt = cfl * model.scheme.h / WIND

    @jax.jit
    def run(u0: jax.Array) -> jax.Array:
        final, _ = integrate(
            model,
            SSPRK3(),
            u0,
            t0=0.0,
            dt=dt,
            n_snapshots=1,
            recorder=SnapshotRecorder((), every=N_STEPS),
            params={},
            checkpoint_inner=False,
        )
        return final

    return run


def _symbol(order: int, theta: float) -> complex:
    """Return ``sigma(theta) = (1 - exp(-i theta)) sum_q c_q exp(i (s + q) theta)``, ``s = -(order - 1)/2``."""
    coefs = UpwindLinear(order).coefficients()
    s0 = -((order - 1) // 2)
    p = sum(float(c) * np.exp(1j * (s0 + q) * theta) for q, c in enumerate(coefs))
    return complex((1.0 - np.exp(-1j * theta)) * p)


def _n_ops(order: int) -> int:
    """Return the contract's ``n_ops = 50 x 3 x (order + 4) + 6 n`` (stages x stencil work, plus the FFT)."""
    return N_STEPS * 3 * (order + 4) + 6 * N_CELLS


def _measure(order: int, m: int, cfl: float) -> tuple[complex, complex]:
    """Return the measured ``g = fft(u_50)[m] / fft(u_0)[m]`` and the predicted ``G^50``."""
    theta = 2.0 * np.pi * m / N_CELLS
    x = (np.arange(N_CELLS) + 0.5) / N_CELLS
    u0 = np.sin(2.0 * np.pi * m * x) * np.sin(theta / 2.0) / (theta / 2.0)
    u50 = np.asarray(_runner(order, cfl)(jnp.asarray(u0)[:, None]))[:, 0]
    assert np.all(np.isfinite(u50))
    g = complex(np.fft.fft(u50)[m] / np.fft.fft(u0)[m])
    big_g = complex(stability_function(SSPRK3_TABLEAU, -cfl * _symbol(order, theta)))
    return g, big_g**N_STEPS


@pytest.mark.parametrize("cfl", CFLS)
@pytest.mark.parametrize("m", MODES)
@pytest.mark.parametrize("order", ORDERS)
def test_amplification_matches_prediction(order: int, m: int, cfl: float) -> None:
    """Von Neumann (Charney, Fjortoft and von Neumann 1950): measured ``g`` equals ``G^50 = R(-nu sigma)^50``.

    Exact cell averages of ``sin(2 pi m x)`` on 64 periodic cells, 50 SSPRK3 steps at CFL ``nu``. Three round-off
    assertions with ``scale = 1`` and ``n_ops = 50 x 3 x (order + 4) + 6 n``: the complex defect ``|g - G^50|``,
    the amplitude error ``| |g| - |G|^50 |`` and the amplitude-weighted phase error ``|G|^50 |arg(g / G^50)|``.
    """
    g, pred = _measure(order, m, cfl)
    label = f"vonneumann order={order} m={m} cfl={cfl}"
    n_ops = _n_ops(order)
    assert_roundoff(abs(g - pred), scale=1.0, n_ops=n_ops, dtype=DTYPE, label=f"{label} complex")
    assert_roundoff(abs(abs(g) - abs(pred)), scale=1.0, n_ops=n_ops, dtype=DTYPE, label=f"{label} amplitude")
    phase = abs(pred) * abs(float(np.angle(g / pred)))
    assert_roundoff(phase, scale=1.0, n_ops=n_ops, dtype=DTYPE, label=f"{label} phase")


def _sympy_symbol(order: int) -> Any:
    """Return ``sigma(theta)`` as an exact SymPy expression from ``UpwindLinear(order).coefficients()``."""
    s0 = -((order - 1) // 2)
    p = sum(
        sp.Rational(c.numerator, c.denominator) * sp.exp(sp.I * (s0 + q) * THETA)
        for q, c in enumerate(UpwindLinear(order).coefficients())
    )
    return sp.expand(sp.expand_complex((1 - sp.exp(-sp.I * THETA)) * p))


def test_prediction_matches_closed_forms() -> None:
    """Upwind symbols (Charney, Fjortoft and von Neumann 1950): exact closed forms and modified-wavenumber order.

    SymPy, exact: ``sigma_1 = 1 - exp(-i theta)``; ``sigma_3 = (1 - cos)^2/3 + i sin (4 - cos)/3``;
    ``sigma_5 = 2 (1 - cos)^3/15 + i (45 sin - 9 sin 2 theta + sin 3 theta)/30``. Exact translation has
    ``sigma = i theta``; the series of ``sigma - i theta`` starts at ``theta^(order + 1)`` with a nonzero
    coefficient. The numeric symbol used by the amplification test equals the SymPy one to round-off.
    """
    c, s = sp.cos(THETA), sp.sin(THETA)
    closed = {
        1: 1 - sp.exp(-sp.I * THETA),
        3: (1 - c) ** 2 / 3 + sp.I * s * (4 - c) / 3,
        5: 2 * (1 - c) ** 3 / 15 + sp.I * (45 * s - 9 * sp.sin(2 * THETA) + sp.sin(3 * THETA)) / 30,
    }
    for order in ORDERS:
        sym = _sympy_symbol(order)
        diff = sp.simplify(sp.expand(sp.expand_trig(sp.expand_complex(sym - closed[order]))))
        assert diff == 0, f"order {order}: sigma - closed form = {diff}"
        series = sp.series(sym - sp.I * THETA, THETA, 0, order + 2).removeO()
        poly = sp.Poly(sp.expand(series), THETA)
        low = [poly.coeff_monomial(THETA**j) for j in range(order + 1)]
        assert all(sp.simplify(a) == 0 for a in low), f"order {order}: low-order error terms {low}"
        assert sp.simplify(poly.coeff_monomial(THETA ** (order + 1))) != 0, f"order {order}: leading term vanished"
        for m in MODES:
            theta = 2.0 * np.pi * m / N_CELLS
            exact = complex(sp.N(sym.subs(THETA, theta), 30))
            assert_roundoff(
                abs(_symbol(order, theta) - exact),
                scale=1.0,
                n_ops=2 * order + 4,
                dtype=DTYPE,
                label=f"symbol order={order} m={m}",
            )

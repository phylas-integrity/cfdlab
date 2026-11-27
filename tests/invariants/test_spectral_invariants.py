"""Galerkin quadratic invariants of the 2D vorticity and 3D rotational spectral models (criterion P06-C04).

Semi-discrete: the dealiased (two_thirds) Galerkin truncation of 2D inviscid vorticity transport
conserves energy ``E = 0.5 sum(w |w_hat|^2 / |k|^2) / N^4`` and enstrophy ``Z = 0.5 sum(w |w_hat|^2) /
N^4`` exactly (Orszag 1971; Canuto et al. 2006), so ``dE/dt`` and ``dZ/dt`` from ``explicit_rhs`` are
round-off; the aliased (``none``) product breaks both (negative control). The 3D rotational form keeps
``u . (u x omega) = omega . (u x omega) = 0`` pointwise, so energy and helicity are conserved for every
rule (Canuto et al. 2007); there is no 3D aliased negative control (contract section 10 item 4).

Fully discrete: SSPRK3 (Shu and Osher 1988) has ``|R(iy)|^2 - 1 = -y^4/12 + y^6/36``, so the drift
``|Q(T) - Q(0)|`` of a quadratic invariant converges at the stepper order 3. The aliased 2D run's
drift does not converge (negative control).

The contract is docs/design/phase-06.md, section 8 P06-C04 (SSPRK3 per ruling Q4). This file
parametrizes over configurations instead of ``registry.select`` by the scoped exception "Phase 06
spectral properties" in docs/decisions/invariants.md; every model is built by the factory of the row
from ``registry.select(family="spectral", equations=...)``. No reference-registry key is used (every
expected value is derived).

References
----------
- S. A. Orszag, J. Atmos. Sci. 28, 1074, 1971, doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Fundamentals in Single
  Domains, Springer, 2006, doi:10.1007/978-3-540-30726-6.
- C. Canuto, M. Y. Hussaini, A. Quarteroni, T. A. Zang, Spectral Methods: Evolution to Complex
  Geometries and Applications to Fluid Dynamics, Springer, 2007, doi:10.1007/978-3-540-30728-0.
- C.-W. Shu, S. Osher, J. Comput. Phys. 77, 439-471, 1988, doi:10.1016/0021-9991(88)90177-5.
"""

import math
from typing import Any, Literal

import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import AbstractObservable, SnapshotRecorder
from cfdlab.spectral.cases import random_velocity3d, random_vorticity2d
from cfdlab.spectral.fourier import FourierGrid, half_spectrum_weights
from cfdlab.spectral.ns2d import Energy2D, Enstrophy2D
from cfdlab.spectral.ns3d import Helicity3D, KineticEnergy3D, curl_hat
from cfdlab.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.invariants

Rule = Literal["none", "two_thirds"]
STEPS = (32, 64, 128, 256)
T_END = 1.0


def _factory(equations: str) -> Any:
    (entry,) = registry.select(family="spectral", equations=equations)
    return entry.factory


def _log2(n: int) -> int:
    return math.ceil(math.log2(n))


def _k2(grid: FourierGrid) -> np.ndarray:
    """``|k|^2`` on the half spectrum (period 2 pi, so k = n), with the mean mode set to 1."""
    modes = [np.fft.fftfreq(n, 1.0 / n) for n in grid.shape[:-1]]
    modes.append(np.fft.rfftfreq(grid.shape[-1], 1.0 / grid.shape[-1]))
    k2 = sum(m.reshape([-1 if i == d else 1 for i in range(grid.ndim)]) ** 2 for d, m in enumerate(modes))
    k2 = np.asarray(k2, dtype=np.float64)
    k2[(0,) * grid.ndim] = 1.0
    return k2


def _rates_2d(rule: Rule, n: int) -> dict[str, tuple[float, float]]:
    """(dQ/dt, scale) for E and Z of inviscid VorticityNS2D on R2(seed 5, k0 = K, amp 1) masked to the rule."""
    model = _factory("ins2d")(n=n, nu=0.0, rule=rule)
    g = model.grid
    k0 = model.dealias.cutoff(g)[0]
    s = random_vorticity2d(g, 5, k0, 1.0) * model.dealias.mask(g)
    nh = np.asarray(model.explicit_rhs(s, 0.0, {}))
    s_np, w, k2 = np.asarray(s), np.asarray(half_spectrum_weights(g)), _k2(g)
    prod, mag = w * np.real(np.conj(s_np) * nh), w * np.abs(s_np) * np.abs(nh)
    n4 = float(n) ** 4
    return {
        "energy": (float(np.sum(prod / k2)) / n4, float(np.sum(mag / k2)) / n4),
        "enstrophy": (float(np.sum(prod)) / n4, float(np.sum(mag)) / n4),
    }


def _rates_3d(rule: Rule, n: int) -> dict[str, tuple[float, float]]:
    """(dQ/dt, scale) for E and H of inviscid RotationalNS3D on R3(seed 3, k0 = K, amp 1, mean 0)."""
    model = _factory("ins3d")(n=n, nu=0.0, rule=rule)
    g = model.grid
    k0 = model.dealias.cutoff(g)[0]
    s = random_velocity3d(g, 3, k0, 1.0, (0.0, 0.0, 0.0)) * model.dealias.mask(g)
    nh = np.asarray(model.explicit_rhs(s, 0.0, {}))
    om, s_np, w = np.asarray(curl_hat(s, g)), np.asarray(s), np.asarray(half_spectrum_weights(g))
    n6 = float(n) ** 6

    def rate(a: np.ndarray, factor: float) -> tuple[float, float]:
        val = factor * float(np.sum(w * np.real(np.sum(np.conj(a) * nh, axis=0)))) / n6
        scale = factor * float(np.sum(w * np.sum(np.abs(a) * np.abs(nh), axis=0))) / n6
        return val, scale

    return {"energy": rate(s_np, 1.0), "helicity": rate(om, 2.0)}


def _drifts(model: Any, s0: Any, observable: AbstractObservable) -> tuple[float, list[float]]:
    """``Q(0)`` and ``|Q(T) - Q(0)|`` for SSPRK3 at T = 1 with 32, 64, 128 and 256 steps."""
    q0 = float(observable(s0, 0.0, {}))
    out: list[float] = []
    for steps in STEPS:
        recorder = SnapshotRecorder((), steps)
        s, _ = integrate(model, SSPRK3(), s0, t0=0.0, dt=T_END / steps, n_snapshots=1, recorder=recorder, params={})
        out.append(abs(float(observable(s, T_END, {})) - q0))
    return q0, out


def _drift_2d(rule: Rule, quantity: str) -> tuple[float, list[float]]:
    model = _factory("ins2d")(n=32, nu=0.0, rule=rule)
    obs = Energy2D(model.grid) if quantity == "energy" else Enstrophy2D(model.grid)
    return _drifts(model, random_vorticity2d(model.grid, 4, 4, 8.0), obs)


def _hs() -> list[float]:
    return [T_END / steps for steps in STEPS]


@pytest.mark.parametrize("n", [16, 32, 64])
def test_semidiscrete_2d(n):
    """Galerkin conservation of E and Z (Orszag 1971): two_thirds dE/dt and dZ/dt from explicit_rhs are round-off.

    n_ops = N (N/2 + 1) + 10 ceil(log2 N) + 20; scales are the sums with |w_hat||N_hat|.
    """
    n_ops = n * (n // 2 + 1) + 10 * _log2(n) + 20
    for quantity, (rate, scale) in _rates_2d("two_thirds", n).items():
        assert_roundoff(rate, scale=scale, n_ops=n_ops, dtype="float64", label=f"semidiscrete_2d_{quantity}_{n}")


@pytest.mark.parametrize("n", [16, 32, 64])
def test_semidiscrete_2d_aliased_breaks(n):
    """Negative control (Orszag 1971): the aliased (none) product on full-band data does not conserve E or Z."""
    n_ops = n * (n // 2 + 1) + 10 * _log2(n) + 20
    for quantity, (rate, scale) in _rates_2d("none", n).items():
        with pytest.raises(ToleranceError):
            assert_roundoff(rate, scale=scale, n_ops=n_ops, dtype="float64", label=f"aliased_2d_{quantity}_{n}")


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("rule", ["two_thirds", "none"])
def test_semidiscrete_3d(rule, n):
    """Rotational form (Canuto et al. 2007): u . (u x omega) = omega . (u x omega) = 0, so dE/dt, dH/dt are round-off.

    Holds for both rules; n_ops = 3 N^2 (N/2 + 1) + 18 ceil(log2 N) + 40.
    """
    n_ops = 3 * n**2 * (n // 2 + 1) + 18 * _log2(n) + 40
    for quantity, (rate, scale) in _rates_3d(rule, n).items():
        assert_roundoff(rate, scale=scale, n_ops=n_ops, dtype="float64", label=f"semidiscrete_3d_{rule}_{quantity}_{n}")


@pytest.mark.parametrize("quantity", ["energy", "enstrophy"])
def test_drift_order_2d(quantity):
    """SSPRK3 drift of a Galerkin invariant is O(dt^3) (Shu and Osher 1988; |R(iy)|^2 - 1 = -y^4/12 + y^6/36).

    Inviscid VorticityNS2D, N = 32, two_thirds, w0 = R2(seed 4, k0 = 4, amp 8), T = 1, 32..256 steps.
    """
    q0, drift = _drift_2d("two_thirds", quantity)
    assert_convergence_order(
        _hs(), drift, expected=3.0, reference_abs=q0, label=f"drift_2d_{quantity}", n_ops_hint=256 * 3 * 70
    )


@pytest.mark.parametrize("quantity", ["energy", "helicity"])
def test_drift_order_3d(quantity):
    """SSPRK3 drift of E and H of the rotational form is O(dt^3) (Shu and Osher 1988).

    Inviscid RotationalNS3D, N = 16, two_thirds, u0 = R3(seed 7, k0 = 2, amp 4, mean 0), T = 1, 32..256 steps.
    """
    model = _factory("ins3d")(n=16, nu=0.0, rule="two_thirds")
    obs = KineticEnergy3D(model.grid) if quantity == "energy" else Helicity3D(model.grid)
    q0, drift = _drifts(model, random_velocity3d(model.grid, 7, 2, 4.0, (0.0, 0.0, 0.0)), obs)
    assert_convergence_order(
        _hs(), drift, expected=3.0, reference_abs=abs(q0), label=f"drift_3d_{quantity}", n_ops_hint=256 * 3 * 112
    )


@pytest.mark.parametrize("quantity", ["energy", "enstrophy"])
def test_drift_aliased_2d_does_not_converge(quantity):
    """Negative control (Orszag 1971): with the none rule the drift-order configuration's drift does not shrink."""
    q0, drift = _drift_2d("none", quantity)
    with pytest.raises(ToleranceError):
        assert_convergence_order(
            _hs(), drift, expected=3.0, reference_abs=q0, label=f"aliased_drift_2d_{quantity}", n_ops_hint=256 * 3 * 70
        )

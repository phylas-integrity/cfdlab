"""P09-C06 viscous vortex methods: core spreading against Lamb-Oseen, PSE rate against nu Lap omega (section 8).

Core spreading (Leonard 1980): a lattice of Gaussian blobs of core ``sigma0 = h`` sampling the Lamb-Oseen vorticity
represents the Lamb-Oseen vortex of variance ``c / 2 + h^2`` up to lattice quadrature errors of order
``exp(-2 pi^2 sigma^2 / h^2)``; ``d sigma^2 / dt = 2 nu`` keeps the offset ``h^2``, so the azimuthal velocity error is
``2 h^2 du/dc + O(h^4)``: order 2 in ``h``. PSE (Degond and Mas-Gallic 1989): with ``eta = (4 / pi) exp(-|x|^2)``
(second moment ``int x_1^2 eta = 2``, derived here with SymPy) the exchange approximates ``nu Lap omega`` at order 2
in ``eps = 2 h`` and conserves ``sum Gamma`` exactly (antisymmetric exchange). Contract: docs/design/phase-09.md
section 8 (P09-C06). No reference-registry key (derived values).
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import GaussianBlobs, blob_velocity
from cfdlab.vortex.cases import lamb_oseen_lattice, pse_lattice
from cfdlab.vortex.pse import pse_exchange
from cfdlab.vortex.stepping import FloatRK4

pytestmark = pytest.mark.verification

NU, C0 = 1.0, 1.0
T0 = C0 / (4.0 * NU)
T1 = 1.5 * T0
N_STEPS = 10
PROBE_ANGLE = 0.37


def _probes() -> tuple[np.ndarray, np.ndarray]:
    r = np.linspace(0.2, 2.0, 32)
    return r, np.stack([r * math.cos(PROBE_ANGLE), r * math.sin(PROBE_ANGLE)], axis=-1)


def _lamb_oseen_u(r: np.ndarray, t: float) -> np.ndarray:
    return -np.expm1(-(r * r) / (4.0 * NU * t)) / (2.0 * math.pi * r)


def _core_spreading_level(h: float) -> tuple[float, float, int, float]:
    """Max azimuthal and radial velocity error at ``T1``, blob count and ``sum Gamma`` after the run."""
    s0 = lamb_oseen_lattice(h, C0, 3.5)
    n = int(s0.gamma.shape[0])
    model = GaussianBlobs(sigma=h, nu=NU, cap=n)
    s, _ = integrate(
        model,
        FloatRK4(),
        s0,
        t0=T0,
        dt=(T1 - T0) / N_STEPS,
        n_snapshots=1,
        recorder=SnapshotRecorder((), N_STEPS),
        params={},
    )
    r, x = _probes()
    u = np.asarray(blob_velocity(jnp.asarray(x), s))
    et = np.array([-math.sin(PROBE_ANGLE), math.cos(PROBE_ANGLE)])
    er = np.array([math.cos(PROBE_ANGLE), math.sin(PROBE_ANGLE)])
    err_t = float(np.max(np.abs(u @ et - _lamb_oseen_u(r, T1))))
    err_r = float(np.max(np.abs(u @ er)))
    return err_t, err_r, n, float(jnp.sum(s.gamma))


@pytest.mark.slow
def test_core_spreading_lamb_oseen_order(record_property):
    """Core-spreading blobs converge at order 2 in h to the Lamb-Oseen azimuthal velocity (Leonard 1980)."""
    hs = (0.2, 0.1, 0.05)
    levels = [_core_spreading_level(h) for h in hs]
    errs = [lv[0] for lv in levels]
    r, _ = _probes()
    u_max = float(np.max(_lamb_oseen_u(r, T1)))
    for h, (et, er, n, circ) in zip(hs, levels, strict=True):
        record_property(f"h{h}", {"err_theta": et, "err_radial": er, "n_blobs": n, "sum_gamma": circ})
    assert_convergence_order(
        list(hs),
        errs,
        expected=2.0,
        reference_abs=u_max,
        label="lamb_oseen_core_spreading",
        n_ops_hint=40 * levels[-1][2],
    )


def _pse_level(h: float) -> tuple[float, float, float, int]:
    """Max PSE vorticity-rate error on r < 3, ``sum rate h^2``, ``sum |rate| h^2`` and the particle count."""
    eps = 2.0 * h
    s = pse_lattice(h, 2.0, 1.0)
    rate_gamma = np.asarray(pse_exchange(s, eps, NU))
    x = np.asarray(s.particles.positions)
    r2 = np.sum(x * x, axis=1)
    rate = rate_gamma / (h * h)
    omega = np.exp(-r2) / math.pi
    exact = NU * omega * (4.0 * r2 - 4.0)
    inside = r2 < 9.0
    err = float(np.max(np.abs(rate - exact)[inside]))
    return err, float(np.sum(rate_gamma)), float(np.sum(np.abs(rate_gamma))), int(x.shape[0])


@pytest.mark.slow
def test_pse_rate_order(record_property):
    """PSE exchange approximates nu Lap omega at order 2 (Degond and Mas-Gallic 1989) and conserves sum Gamma."""
    hs = (0.1, 0.05, 0.025)
    errs = []
    for h in hs:
        err, total, mag, n = _pse_level(h)
        errs.append(err)
        record_property(f"h{h}", {"err": err, "sum_rate_h2": total, "sum_abs_rate_h2": mag, "n": n})
        assert_roundoff(abs(total), scale=mag, n_ops=n, dtype="float64", label=f"pse_circulation_rate{h}")
    assert_convergence_order(list(hs), errs, expected=2.0, reference_abs=4.0 / math.pi, label="pse_rate")


def test_pse_kernel_moments():
    """PSE kernel eta = (4/pi) exp(-|x|^2) has int x_1^2 eta = 2 (Laplacian moment condition), int eta = 4."""
    x1, x2 = sp.symbols("x1 x2", real=True)
    eta = 4 / sp.pi * sp.exp(-(x1**2) - x2**2)
    m2 = sp.integrate(x1**2 * eta, (x1, -sp.oo, sp.oo), (x2, -sp.oo, sp.oo))
    m0 = sp.integrate(eta, (x1, -sp.oo, sp.oo), (x2, -sp.oo, sp.oo))
    m11 = sp.integrate(x1 * x2 * eta, (x1, -sp.oo, sp.oo), (x2, -sp.oo, sp.oo))
    assert sp.simplify(m2 - 2) == 0
    assert sp.simplify(m0 - 4) == 0
    assert m11 == 0

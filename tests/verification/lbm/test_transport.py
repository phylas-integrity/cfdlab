"""Transport coefficients of the registered lattice Boltzmann rows: shear viscosity and sound speed (P08-C03).

Shear viscosity. The Chapman-Enskog expansion of every row (BGK, TRT with the even rate ``tau``, MRT with
``s_nu = 1/tau``, KBC with ``beta = 1/(2 tau)``) gives the Navier-Stokes equations with kinematic viscosity
``nu = c_s^2 (tau - 1/2)``, ``c_s^2 = 1/3`` (Qian, d'Humieres and Lallemand 1992; Kruger et al. 2017 ch. 4). A
transverse shear wave ``u_1 = A sin(k i_0)`` decays as ``exp(-nu k^2 t)``; the measured ``nu`` converges to that
value at order 2 in ``1/N`` with ``k = 2 pi / N`` (diffusive scaling, ``t ~ N^2``). The first ``t_1 = N^2/32``
steps are skipped (non-hydrodynamic transient of the equilibrium initialisation), then ``a_1 = |u_1 hat|`` at
``t_1`` and ``a_2`` at ``t_1 + N^2/8`` give ``nu_meas = ln(a_1/a_2) / (k^2 N^2/8)``.

Sound speed. A small-amplitude standing density wave ``rho = 1 + 1e-6 cos(k i_0)``, ``u = 0`` oscillates at
``omega = c(N) k`` with ``c(N) -> c_s = 1/sqrt(3)`` at order 2 in ``1/N``. ``omega`` is measured in the time domain
by the two-mode Prony fit ``cfdlab.lbm.analysis.acoustic_frequency`` (Hauer, Demeure and Scharf 1990) of ``Re
rho hat(t)``, ``t = N .. 3N`` (the first ``N`` steps let the non-hydrodynamic modes decay). KBC has no
linearization at equilibrium, so the time domain is used for every row (contract revision 2). The Prony relative
prediction residual is logged with ``record_property`` only, never asserted (revision 3, review 2 gap 1).

Grids are ``(N, 2)`` and ``(N, 2, 2)`` (amendments 6 and 7: the model rejects extent 1; the transverse axes are
uniform and periodic, so the solution is the 1D one). Fast tier: the four D2Q9 rows at ``tau = 0.8``; the five 3D
rows and every ``tau = 0.55`` case are ``slow``. Models come from ``registry.select(family="lbm")`` factories by key
(TRT ``magic = 3/16`` and the MRT default rates are the factory defaults). Expected values are derived (no registry
key): ``c_s^2 (tau - 1/2)`` and ``1/sqrt(3)``. Contract docs/design/phase-08.md section 8 P08-C03.

References
----------
- Qian, Y. H., d'Humieres, D. and Lallemand, P. (1992). Lattice BGK models for Navier-Stokes equation. Europhys.
  Lett. 17, 479-484. doi:10.1209/0295-5075/17/6/001
- Kruger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. and Viggen, E. M. (2017). The Lattice Boltzmann
  Method: Principles and Practice. Springer. doi:10.1007/978-3-319-44649-3
- Hauer, J. F., Demeure, C. J. and Scharf, L. L. (1990). Initial results in Prony analysis of power system response
  signals. IEEE Trans. Power Syst. 5, 80-89. doi:10.1109/59.49090
"""

import math
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import AbstractObservable, SnapshotRecorder, SolverEntry
from cfdlab.lbm.analysis import acoustic_frequency, fourier_coefficient
from cfdlab.lbm.cases import shear_wave_state
from cfdlab.lbm.lattices import Lattice, equilibrium, macroscopic
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel, LatticeBoltzmannStep
from cfdlab.testing.tolerances import assert_convergence_order
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.verification

ENTRIES: tuple[SolverEntry, ...] = registry.select(family="lbm")
CS = 1.0 / math.sqrt(3.0)
TAU = 0.8
TAU_LOW = 0.55
SHEAR_AMPLITUDE = 1e-3
SOUND_AMPLITUDE = 1e-6
LEVELS = (16, 32, 64, 128)
SHEAR_LOW_LEVELS = (32, 64, 128)  # N = 16 is pre-asymptotic for TRT at tau = 0.55 (local 4.081)
SOUND_LOW_LEVELS_KBC_D2Q9 = (32, 64, 128)  # with N = 16 the fit is 1.858, inside the slack by only 0.008
DTYPE = "float64"


def _is_2d(entry: SolverEntry) -> bool:
    return ".d2q9." in entry.metadata.key


def _params(slow_3d: bool) -> list[Any]:
    """One param per row by key; ``slow`` on the 3D rows when ``slow_3d``."""
    out: list[Any] = []
    for e in ENTRIES:
        marks = () if (_is_2d(e) or not slow_3d) else (pytest.mark.slow,)
        out.append(pytest.param(e, id=e.metadata.key, marks=marks))
    return out


class _Line(AbstractObservable):
    """Test-local observable: the populations on the line ``i_1 (= i_2) = 0`` along axis 0, shape ``(N, q)``."""

    name: ClassVar[str] = "line"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return s[(slice(None),) + (0,) * (s.ndim - 2)]


def _model(entry: SolverEntry, n: int, tau: float) -> AbstractLatticeBoltzmannModel:
    """Periodic ``(n, 2[, 2])`` model of the row from its registry factory."""
    d = 2 if _is_2d(entry) else 3
    model = entry.factory(shape=(n, *(2,) * (d - 1)), tau=tau)
    assert isinstance(model, AbstractLatticeBoltzmannModel)
    return model


def _run_lines(model: AbstractLatticeBoltzmannModel, f0: Any, every: int, n_snapshots: int) -> np.ndarray[Any, Any]:
    """Return the recorded lines ``(n_snapshots, N, q)`` after every ``every`` steps from ``t = 0``."""
    _, (lines,) = integrate(
        model,
        LatticeBoltzmannStep(),
        f0,
        t0=0.0,
        dt=1.0,
        n_snapshots=n_snapshots,
        recorder=SnapshotRecorder((_Line(),), every),
        params={},
        checkpoint_inner=False,
    )
    return np.asarray(lines)


def _shear_error(entry: SolverEntry, n: int, tau: float) -> tuple[float, int]:
    """Return ``|nu_meas - c_s^2 (tau - 1/2)|`` at level ``n`` and the steps run (``t_1 + N^2/8``)."""
    model = _model(entry, n, tau)
    lat: Lattice = model.lattice
    t1 = n * n // 32
    f0 = shear_wave_state(lat, n, SHEAR_AMPLITUDE)
    lines = _run_lines(model, f0, t1, 5)  # snapshots at t_1, 2 t_1, ..., 5 t_1 = t_1 + N^2/8
    amp = []
    for idx in (0, 4):
        _, u = macroscopic(lat, jnp.asarray(lines[idx]))
        amp.append(abs(fourier_coefficient(u[:, 1])))
    k = 2.0 * math.pi / n
    nu_meas = math.log(amp[0] / amp[1]) / (k * k * (4 * t1))
    return abs(nu_meas - (tau - 0.5) / 3.0), 5 * t1


def _check_shear(entry: SolverEntry, tau: float, levels: tuple[int, ...], record_property: Any) -> None:
    errs = []
    steps = 0
    for n in levels:
        err, steps = _shear_error(entry, n, tau)
        errs.append(err)
    record_property("shear_errors", errs)
    nu = (tau - 0.5) / 3.0
    ops = _model(entry, levels[-1], tau).collision.ops_per_node()
    assert_convergence_order(
        [1.0 / n for n in levels],
        errs,
        expected=2.0,
        reference_abs=nu,
        label=f"lbm_shear_viscosity_{entry.metadata.key}_tau{tau}",
        dtype=DTYPE,
        n_ops_hint=steps * ops,
    )


@pytest.mark.parametrize("entry", _params(slow_3d=True))
def test_shear_viscosity(entry, record_property):
    """Chapman-Enskog shear viscosity nu = c_s^2 (tau - 1/2) from shear-wave decay, order 2 in 1/N (tau = 0.8).

    Qian, d'Humieres and Lallemand 1992; Kruger et al. 2017 section 4.3. Levels N = 16 .. 128, floor PLATEAU_FACTOR
    C_ROUNDOFF gamma(t_2(N_max) ops_per_node) nu (contract P08-C03).
    """
    _check_shear(entry, TAU, LEVELS, record_property)


@pytest.mark.slow
@pytest.mark.parametrize("entry", _params(slow_3d=False))
def test_shear_viscosity_low_tau(entry, record_property):
    """Chapman-Enskog shear viscosity nu = c_s^2 (tau - 1/2) at tau = 0.55 (nu = 1/60), order 2, N = 32 .. 128.

    Qian, d'Humieres and Lallemand 1992; Kruger et al. 2017 section 4.3 (contract P08-C03; N = 16 pre-asymptotic).
    """
    _check_shear(entry, TAU_LOW, SHEAR_LOW_LEVELS, record_property)


def _sound_error(entry: SolverEntry, n: int, tau: float) -> tuple[float, float]:
    """Return ``|omega/k - 1/sqrt(3)|`` of the standing density wave at level ``n`` and the Prony residual."""
    model = _model(entry, n, tau)
    lat: Lattice = model.lattice
    shape = model.shape
    k = 2.0 * math.pi / n
    i0 = np.arange(n, dtype=np.float64).reshape((n,) + (1,) * (lat.d - 1))
    rho = np.broadcast_to(1.0 + SOUND_AMPLITUDE * np.cos(k * i0), shape)
    f0 = equilibrium(lat, jnp.asarray(rho), jnp.zeros((*shape, lat.d), dtype=jnp.float64))
    lines = _run_lines(model, f0, 1, 3 * n)  # t = 1 .. 3N
    series = np.asarray([fourier_coefficient(jnp.asarray(line.sum(axis=-1))).real for line in lines])
    omega, residual = acoustic_frequency(jnp.asarray(series[n - 1 :]))  # t = N .. 3N
    return abs(omega / k - CS), residual


def _check_sound(entry: SolverEntry, tau: float, levels: tuple[int, ...], record_property: Any) -> None:
    errs = []
    for n in levels:
        err, residual = _sound_error(entry, n, tau)
        errs.append(err)
        record_property(f"prony_residual_{n}", residual)  # diagnostic only (review 2 gap 1)
    record_property("sound_errors", errs)
    ops = _model(entry, levels[-1], tau).collision.ops_per_node()
    assert_convergence_order(
        [1.0 / n for n in levels],
        errs,
        expected=2.0,
        reference_abs=CS,
        label=f"lbm_sound_speed_{entry.metadata.key}_tau{tau}",
        dtype=DTYPE,
        n_ops_hint=3 * levels[-1] * ops,
    )


@pytest.mark.parametrize("entry", _params(slow_3d=True))
def test_sound_speed(entry, record_property):
    """Lattice sound speed omega/k -> c_s = 1/sqrt(3) at order 2 in 1/N, time-domain Prony fit (tau = 0.8).

    Qian, d'Humieres and Lallemand 1992; Kruger et al. 2017 section 4.1; Hauer, Demeure and Scharf 1990 (two-mode
    linear prediction). Levels N = 16 .. 128; the Prony residual is logged, not asserted (contract P08-C03).
    """
    _check_sound(entry, TAU, LEVELS, record_property)


@pytest.mark.slow
@pytest.mark.parametrize("entry", _params(slow_3d=False))
def test_sound_speed_low_tau(entry, record_property):
    """Lattice sound speed omega/k -> c_s = 1/sqrt(3) at order 2 in 1/N at tau = 0.55, time-domain Prony fit.

    Qian, d'Humieres and Lallemand 1992; Kruger et al. 2017 section 4.1. Levels N = 16 .. 128 (KBC D2Q9: 32 .. 128,
    contract P08-C03); the Prony residual is logged, not asserted.
    """
    levels = SOUND_LOW_LEVELS_KBC_D2Q9 if entry.metadata.key == "lbm.d2q9.kbc" else LEVELS
    _check_sound(entry, TAU_LOW, levels, record_property)

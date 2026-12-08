"""Rayleigh-Benard onset in a periodic layer heated from below (criterion P05-C11).

Laws and benchmark checked: linear stability of the conduction state of the Boussinesq equations between two
horizontal plates (Rayleigh 1916; Chandrasekhar 1961, chapter II). The growth rate ``sigma(Ra)`` is the largest
real part of the eigenvalues of the Jacobian of the MAC tendency restricted to the discretely solenoidal
subspace (``rb_growth_rate``, contract section 4.10); onset is ``sigma(Ra_h) = 0``. ``Ra_h`` is found by secant
iteration from the bracket ``(0.99 Ra_ref, 1.01 Ra_ref)`` (at most 8 iterations, stop at
``|Delta Ra| <= 1e-9 Ra_ref``) and compared with ``Ra_ref`` within the 1 percent band of the criterion
(docs/decisions/references.md, P05-C11).

- Free-free (``FreeSlip`` plates, gates.md rule 1): the test derives ``Ra_ref = 27 pi^4 / 4`` and the
  minimizing wavenumber ``k = pi / sqrt 2`` itself in SymPy from the dispersion relation
  ``Ra(k) = (pi^2 + k^2)^3 / k^2`` (Rayleigh 1916, eqs. 39 to 44) and never reads the stored number.
- Rigid-rigid (no-slip order 2, rule 2): ``Ra_ref`` and ``k`` from the registry keys
  ``chandrasekhar1961_ra_c.rigid_rigid`` and ``.rigid_rigid_k``. While they are UNVERIFIED the test fails with
  ``UnverifiedReference`` (P05-C11 blocked, kind reference, BLOCKERS.md).

The box is one wavelength ``2 pi / k`` wide (periodic), height 1, ``nx = 16``, ``ny = 32`` (free-free) or 64
(rigid-rigid), ``T = 1`` low and 0 high, ``Pr = 0.71``. Contract docs/design/phase-05.md section 10 P05-C11.

References
----------
- Rayleigh, Lord (1916). On convection currents in a horizontal layer of fluid, when the higher temperature is
  on the under side. Phil. Mag. (6) 32, 529-546. doi:10.1080/14786441608635602
- Chandrasekhar, S. (1961). Hydrodynamic and Hydromagnetic Stability. Oxford, Clarendon Press, chapter II
  (no DOI).
- Reid, W. H. and Harris, D. L. (1958). Some further results on the Benard problem. Phys. Fluids 1, 102-110.
  doi:10.1063/1.1705871
"""

import math

import numpy as np
import pytest
import sympy as sp

from cfdlab.incompressible.boussinesq import (
    BoussinesqMAC,
    conduction_state,
    make_boussinesq,
    rb_growth_rate,
    solenoidal_basis,
)
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band

pytestmark = pytest.mark.validation

PR = 0.71
NX = 16
NY_FREE = 32
NY_RIGID = 64
BRACKET = (0.99, 1.01)
BAND = 0.01  # criterion text of P05-C11 (docs/decisions/references.md)
MAX_SECANT = 8
SECANT_STOP = 1.0e-9


def _derive_free_free() -> tuple[float, float]:
    """Minimize ``Ra(k) = (pi^2 + k^2)^3 / k^2`` over ``k > 0`` in SymPy (Rayleigh 1916, eqs. 39 to 44)."""
    k = sp.symbols("k", positive=True)
    ra = (sp.pi**2 + k**2) ** 3 / k**2
    crit = sp.solve(sp.diff(ra, k), k)
    assert len(crit) == 1, crit
    k_c = sp.nsimplify(crit[0])
    assert sp.simplify(k_c - sp.pi / sp.sqrt(2)) == 0, k_c
    curvature = sp.simplify(sp.diff(ra, k, 2).subs(k, k_c))
    assert sp.simplify(curvature - 36 * sp.pi**2) == 0, curvature  # minimum: d2Ra/dk2 = 36 pi^2 > 0
    ra_c = sp.simplify(ra.subs(k, k_c))
    assert sp.simplify(ra_c - sp.Rational(27, 4) * sp.pi**4) == 0, ra_c
    return float(ra_c), float(k_c)


def _sigma(model: BoussinesqMAC, basis, ra: float) -> float:
    params = {"Ra": ra, "Pr": PR}
    return float(rb_growth_rate(model, conduction_state(model, params), params, basis))


def _secant(model: BoussinesqMAC, basis, ra_ref: float) -> tuple[float, float, float]:
    """Return ``sigma(0.99 Ra_ref)``, ``sigma(1.01 Ra_ref)`` and the secant root ``Ra_h`` of ``sigma``."""
    r0, r1 = BRACKET[0] * ra_ref, BRACKET[1] * ra_ref
    s0, s1 = _sigma(model, basis, r0), _sigma(model, basis, r1)
    s_lo, s_hi = s0, s1
    for _ in range(MAX_SECANT):
        r2 = r1 - s1 * (r1 - r0) / (s1 - s0)
        r0, s0 = r1, s1
        r1, s1 = r2, _sigma(model, basis, r2)
        if abs(r1 - r0) <= SECANT_STOP * ra_ref:
            return s_lo, s_hi, r1
    raise AssertionError(f"secant did not converge: Ra = ({r0!r}, {r1!r}), sigma = ({s0!r}, {s1!r})")


def _check_onset(model: BoussinesqMAC, basis, ra_ref: float, label: str) -> None:
    s_lo, s_hi, ra_h = _secant(model, basis, ra_ref)
    assert_within_band(float(np.sign(s_lo)), ref=-1.0, band=0.0, label=f"{label}_sign_lo", band_kind="proposed")
    assert_within_band(float(np.sign(s_hi)), ref=1.0, band=0.0, label=f"{label}_sign_hi", band_kind="proposed")
    assert_within_band(ra_h, ref=ra_ref, band=BAND * ra_ref, label=f"{label}_ra_c", band_kind="proposed")


@pytest.mark.slow
def test_free_free_onset():
    """Free-free onset ``Ra_c = 27 pi^4 / 4`` at ``k = pi / sqrt 2`` (Rayleigh 1916), derived here in SymPy.

    The uniform horizontal flow (an exact neutral mode between free-slip plates) is removed from the basis.
    """
    ra_ref, k = _derive_free_free()
    model = make_boussinesq(shape=(NX, NY_FREE), upper=(2 * math.pi / k, 1.0), periodic_x=True, free_slip=True)
    basis = solenoidal_basis(model, True)
    _check_onset(model, basis, ra_ref, "rb_free_free")


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
def test_rigid_rigid_onset():
    """Rigid-rigid onset ``Ra_c`` at ``k_c`` (Chandrasekhar 1961, chapter II; Reid and Harris 1958), rule 2 keys."""
    ra_ref = float(reference("chandrasekhar1961_ra_c.rigid_rigid").value)
    k = float(reference("chandrasekhar1961_ra_c.rigid_rigid_k").value)
    model = make_boussinesq(shape=(NX, NY_RIGID), upper=(2 * math.pi / k, 1.0), periodic_x=True, free_slip=False)
    basis = solenoidal_basis(model, False)
    _check_onset(model, basis, ra_ref, "rb_rigid_rigid")

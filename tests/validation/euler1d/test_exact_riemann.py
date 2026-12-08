"""Exact Riemann solver star states against Toro's tabulated values (criterion P03-C01).

The exact solution of the Riemann problem for the 1D Euler equations has a star region of constant pressure
``p_*`` and velocity ``u_*`` between the outer waves; ``p_*`` is the root of the pressure function
``f(p) = f_L(p) + f_R(p) + u_R - u_L`` and ``u_* = (u_L + u_R)/2 + (f_R(p_*) - f_L(p_*))/2`` (Toro 2009,
chapter 4; Godunov 1959). ``exact_star_state`` (Newton from the two-rarefaction guess, ``N_ITER`` steps,
relative-change stop ``RTOL``, ``gamma = 1.4``) is compared with Toro's printed star values of tests 1 to 5.

Reference keys (contract docs/design/phase-03.md, sections 10 P03-C01 and 13): ``toro2009_table4_1`` (initial
states, array ``(5, 7)``: test, ``rho_L, u_L, p_L, rho_R, u_R, p_R``) and ``toro2009_table4_2`` (star values,
array ``(5, 5)``: test, ``p_star, u_star, p_star_unit, u_star_unit``). The band of each value is one unit in its
last printed digit, ``band_kind`` from the entry (``"proposed"``, docs/decisions/fv.md item vi). Both keys are
UNVERIFIED (amendment 10): the test carries ``slow`` (docs/decisions/fv.md item vii) and raises
``UnverifiedReference`` until they are VERIFIED, so P03-C01 is reference-blocked, not weakened. Registry-free
companions are in tests/unit/fv/test_exact_riemann.py (amendment 9 keeps both basenames).

References
----------
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer, chapter 4.
  doi:10.1007/b79761
- Godunov, S. K. (1959), A difference method for numerical calculation of discontinuous solutions of the
  equations of hydrodynamics, Matematicheskii Sbornik 47(89), 271-306 (no DOI).
"""

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.fv.riemann.exact import exact_star_state
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band

pytestmark = pytest.mark.validation

INITIAL_KEY = "toro2009_table4_1"
STAR_KEY = "toro2009_table4_2"
GAMMA = 1.4  # stated with the tests by Toro (quoted in the entry notes)
N_ITER = 20
RTOL = 1e-15  # Newton stopping rule of contract section 5.2, not an assertion tolerance
TESTS = (1, 2, 3, 4, 5)


def _pressure_function(p: float, left: np.ndarray[Any, Any], right: np.ndarray[Any, Any]) -> float:
    """Return ``f(p) = f_L(p) + f_R(p) + u_R - u_L`` (Toro 2009, chapter 4), for the log only."""

    def f_k(state: np.ndarray[Any, Any]) -> float:
        rho, _, pk = (float(v) for v in state)
        if p > pk:
            a_k = 2.0 / ((GAMMA + 1.0) * rho)
            b_k = (GAMMA - 1.0) / (GAMMA + 1.0) * pk
            return (p - pk) * np.sqrt(a_k / (p + b_k))
        c_k = np.sqrt(GAMMA * pk / rho)
        return 2.0 * c_k / (GAMMA - 1.0) * ((p / pk) ** ((GAMMA - 1.0) / (2.0 * GAMMA)) - 1.0)

    return f_k(left) + f_k(right) + float(right[1] - left[1])


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow
@pytest.mark.parametrize("k", TESTS, ids=[f"test{k}" for k in TESTS])
def test_star_state_matches_toro_table_4_2(k: int) -> None:
    """Exact star state (Toro 2009, chapter 4) of Toro test ``k`` within the printed precision of Table 4.2.

    Keys ``toro2009_table4_1`` (initial states) and ``toro2009_table4_2`` (``p_*``, ``u_*`` and one unit in the
    last printed digit of each): ``assert_within_band(star.p, ref = s[i, 1], band = s[i, 3])`` and
    ``assert_within_band(star.u, ref = s[i, 2], band = s[i, 4])``, ``band_kind`` from the entry. Logged:
    Newton iterations and ``|f(p_*)|``.
    """
    t = reference(INITIAL_KEY).value
    ref = reference(STAR_KEY)
    s = ref.value
    assert isinstance(t, np.ndarray)
    assert isinstance(s, np.ndarray)
    assert t.shape == (5, 7), f"{INITIAL_KEY}: expected shape (5, 7), got {t.shape}"
    assert s.shape == (5, 5), f"{STAR_KEY}: expected shape (5, 5), got {s.shape}"
    i = k - 1
    assert t[i, 0] == s[i, 0] == k, f"row {i}: test numbers {t[i, 0]}, {s[i, 0]} != {k}"
    left, right = t[i, 1:4], t[i, 4:7]
    star = exact_star_state(jnp.asarray(left), jnp.asarray(right), GAMMA, n_iter=N_ITER, rtol=RTOL)
    p_star, u_star = float(star.p), float(star.u)
    print(
        f"test{k}: p* {p_star:.10g} u* {u_star:.10g} iterations {int(star.iterations)} "
        f"|f(p*)| {abs(_pressure_function(p_star, left, right)):.3e}"
    )
    assert_within_band(
        p_star, ref=float(s[i, 1]), band=float(s[i, 3]), label=f"{STAR_KEY}.test{k}.p_star", band_kind=ref.band_kind
    )
    assert_within_band(
        u_star, ref=float(s[i, 2]), band=float(s[i, 4]), label=f"{STAR_KEY}.test{k}.u_star", band_kind=ref.band_kind
    )

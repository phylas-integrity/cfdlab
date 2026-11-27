"""ETDRK4 phi functions near zero and fourth-order convergence on Kuramoto-Sivashinsky (criterion P02-C05).

The phi functions ``phi_k(z) = (e^z - sum_{m<k} z^m/m!)/z^k`` are evaluated by the cancellation-free
contour average of Kassam and Trefethen (2005), section 3 (full circle, ``M = 32`` points, radius 1),
and compared with the direct formula in 50-digit mpmath arithmetic (``1/k!`` at ``z = 0``). A negative
control shows that the direct float64 formula fails near zero by far more than the round-off scale, so
the scale discriminates. ETDRK4 (Cox and Matthews 2002, eqs. (26)-(29)) has classical order 4
(non-stiff limit; intermediate-stiffness order reduction, Hochbruck and Ostermann 2010, is why the gate
uses 64 modes); it is measured on the Kuramoto-Sivashinsky equation of Kassam and Trefethen (2005),
section 6, against a self-convergent ETDRK4 reference at ``dt = 40/2^15``. The contract is
docs/design/phase-02.md revision 3, section 10 P02-C05 and section 11 findings 5 and 6. No
reference-registry key is used (all expected values are derived or computed in 50-digit arithmetic).

References
----------
- Cox, S. M. and Matthews, P. C. (2002), Exponential time differencing for stiff systems, Journal of
  Computational Physics 176, 430-455. doi:10.1006/jcph.2002.6995
- Kassam, A.-K. and Trefethen, L. N. (2005), Fourth-order time-stepping for stiff PDEs, SIAM Journal on
  Scientific Computing 26, 1214-1233. doi:10.1137/S1064827502410633
- Hochbruck, M. and Ostermann, A. (2010), Exponential integrators, Acta Numerica 19, 209-286.
  doi:10.1017/S0962492910000048
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

from cfdlab.testing.problems import KuramotoSivashinsky
from cfdlab.testing.tolerances import (
    PLATEAU_FACTOR,
    assert_convergence_order,
    assert_roundoff,
    roundoff_atol,
)
from cfdlab.time.exponential import ETDRK4, DiagonalLinearOperator, check_linear_part, phi_functions

pytestmark = pytest.mark.verification

# contour configuration (section 10 P02-C05 and P02-C01: n_points = 32, radius = 1)
N_POINTS = 32
RADIUS = 1.0
MP_DPS = 50  # mpmath working digits of the reference
PHI_ORDERS = (1, 2, 3)
PHI_N_OPS = N_POINTS + max(PHI_ORDERS) + 8  # M + k + 8 = 43 (contract value, used for every k)
DISCRIMINATION_FACTOR = 1000.0  # negative control: direct error above 1000 roundoff_atol(43, S_k)
DIRECT_FAIL_Z = -1.0e-8

# the contract's evaluation points (section 10 P02-C05)
PHI_POINTS: tuple[complex | float, ...] = (
    0.0,
    1.0e-12,
    -1.0e-12,
    -1.0e-11,
    1.0e-10,
    -1.0e-10,
    -1.0e-9,
    1.0e-8,
    -1.0e-8,
    -1.0e-7,
    1.0e-6,
    -1.0e-6,
    -1.0e-5,
    1.0e-4,
    -1.0e-4,
    -1.0e-3,
    1.0e-2,
    -1.0e-2,
    -0.1,
    1.0,
    -1.0,
    -1.0 + 0.02j,
    1.0e-8j,
    1.0e-5j,
    0.01j,
    10.0j,
    -10.0,
    -100.0,
)

# Kuramoto-Sivashinsky order case (section 10 P02-C05, section 11 finding 5)
KS_N = 64
KS_T = 40.0
KS_DTS = (1.0 / 2.0, 1.0 / 4.0, 1.0 / 8.0, 1.0 / 16.0, 1.0 / 32.0)
KS_REF_STEPS = 2**15  # reference dt = 40/2^15
KS_CHECK_STEPS = 2**14  # self-difference check of the reference
ETDRK4_EVALS = 4  # explicit right-hand-side evaluations per ETDRK4 step (e in the section 10 rule)
EXPECTED_ORDER = 4.0
LINEAR_PART_N_OPS = 4  # k^2, k^4, difference, product with v


def _phi_reference(z: complex | float, k: int) -> complex:
    """Return ``phi_k(z) = (e^z - sum_{m<k} z^m/m!)/z^k`` in 50-digit mpmath arithmetic (``1/k!`` at 0)."""
    with mp.workdps(MP_DPS):
        zz = mp.mpc(z.real, z.imag) if isinstance(z, complex) else mp.mpf(z)
        if zz == 0:
            return complex(mp.mpf(1) / mp.factorial(k))
        partial = mp.fsum(zz**m / mp.factorial(m) for m in range(k))
        return complex((mp.exp(zz) - partial) / zz**k)


def _contour_scale(z: complex | float, k: int) -> float:
    """Return ``S_k(z) = (1/M) sum_j (|e^{t_j}| + sum_{m<k} |t_j|^m/m!)/|t_j|^k``, ``t_j = z + r w_j``."""
    w = RADIUS * np.exp(2j * np.pi * (np.arange(1, N_POINTS + 1) - 0.5) / N_POINTS)
    at = np.abs(z + w)
    terms = np.abs(np.exp(z + w)) + sum(at**m / math.factorial(m) for m in range(k))
    return float(np.mean(terms / at**k))


def _phi_direct(z: float, k: int) -> float:
    """Return the direct float64 formula ``(e^z - sum_{m<k} z^m/m!)/z^k`` (cancels near ``z = 0``)."""
    zz = np.float64(z)
    partial = sum(zz**m / math.factorial(m) for m in range(k))
    return float((np.exp(zz) - partial) / zz**k)


@pytest.mark.parametrize("k", PHI_ORDERS)
def test_phi_contour_accurate(k: int) -> None:
    """Kassam-Trefethen contour average: phi_k matches 50-digit mpmath at round-off of the summed contour terms.

    Law: the trapezoidal rule on a circle around ``z`` integrates the entire function ``phi_k``
    (Cauchy integral formula) with geometric accuracy, and every node is at distance ``r`` from
    ``z``, so no cancellation occurs near ``z = 0``. Round-off bound: ``n_ops = M + k + 8 = 43``,
    ``scale = S_k(z)`` (summed term magnitudes of the contour average).
    """
    for z in PHI_POINTS:
        phi = phi_functions(jnp.asarray(z), n_max=k, n_points=N_POINTS, radius=RADIUS)[k]
        err = abs(complex(phi) - _phi_reference(z, k))
        assert_roundoff(err, scale=_contour_scale(z, k), n_ops=PHI_N_OPS, dtype="float64", label=f"phi_{k}(z={z!r})")


def test_direct_formula_fails_near_zero() -> None:
    """Negative control: the direct phi formula cancels catastrophically at ``z = -1e-8``.

    Law: ``e^z - sum_{m<k} z^m/m!`` loses ``k log10(1/|z|)`` digits (subtractive cancellation), so
    the float64 direct errors (about 1e-8, 1, 1e8 for ``k = 1, 2, 3``) exceed
    ``1000 roundoff_atol(43, S_k)`` (about 1e-10): the contour round-off scale discriminates.
    """
    for k in PHI_ORDERS:
        err = abs(_phi_direct(DIRECT_FAIL_Z, k) - _phi_reference(DIRECT_FAIL_Z, k))
        bound = DISCRIMINATION_FACTOR * roundoff_atol(PHI_N_OPS, _contour_scale(DIRECT_FAIL_Z, k), "float64")
        assert err > bound, f"direct phi_{k}({DIRECT_FAIL_Z}): error {err:.3e} not above {bound:.3e}"


@pytest.mark.parametrize(("dtype", "out_dtype"), [("float32", "float32"), ("complex64", "complex64")])
def test_phi_dtype(dtype: str, out_dtype: str) -> None:
    """Dtype rule (section 2.1): float32 input gives float32 phi values, complex64 gives complex64."""
    z = jnp.asarray([-1.0e-3, -0.5, -2.0], dtype=dtype)
    out = phi_functions(z, n_max=3, n_points=N_POINTS, radius=RADIUS)
    assert len(out) == 4
    for k, phi in enumerate(out):
        assert phi.dtype == jnp.dtype(out_dtype), f"phi_{k}: dtype {phi.dtype}, want {out_dtype}"
        assert phi.shape == z.shape


@eqx.filter_jit
def _final_state(stepper: ETDRK4, model: KuramotoSivashinsky, y0: Any, params: Any, dt: Any, n: Any) -> Any:
    """Return the state after ``n`` steps of ``dt`` (``dt`` and ``n`` traced; time advanced as ``t + dt``)."""
    ss = stepper.init(model, y0, 0.0, dt, params)

    def body(_: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        s, t = carry
        s, _ss = stepper.step(model, s, ss, t, dt, params)
        return s, t + dt

    s, _t = jax.lax.fori_loop(0, n, body, (y0, jnp.zeros((), jnp.result_type(float))))
    return s


def _ks_run(stepper: ETDRK4, model: KuramotoSivashinsky, v0: Any, n_steps: int) -> Any:
    dt = jnp.asarray(KS_T / n_steps, dtype=jnp.result_type(float))
    return model.to_physical(_final_state(stepper, model, v0, {}, dt, jnp.asarray(n_steps)))


def test_ks_etdrk4_order() -> None:
    """ETDRK4 (Cox and Matthews 2002) converges with order 4 on Kuramoto-Sivashinsky, N = 64, T = 40.

    Law: classical order 4 of ETDRK4 in the non-stiff limit, observed at N = 64 without the
    intermediate-stiffness order reduction seen at N = 128 (Hochbruck and Ostermann 2010; section
    11 finding 5). Reference: ETDRK4 at ``dt = 40/2^15``; error ``max_x |u(T) - u_ref(T)|`` on the
    physical grid. ``reference_abs = max |u_ref(T)|``, ``n_ops_hint = 1280 * 4 * (4 log2 N + 10)``.
    Also checks the model/operator consistency ``check_linear_part`` at round-off.
    """
    model = KuramotoSivashinsky(n=KS_N)
    linear: DiagonalLinearOperator = model.linear_part()
    stepper = ETDRK4(linear=linear, n_points=N_POINTS, radius=RADIUS)
    v0 = model.initial_state()
    params: dict[str, Any] = {}

    defect = float(check_linear_part(model, linear, v0, 0.0, params))
    lin_scale = float(jnp.max(jnp.abs(linear.eigenvalues)) * jnp.max(jnp.abs(v0)))
    assert_roundoff(defect, scale=lin_scale, n_ops=LINEAR_PART_N_OPS, dtype="float64", label="ks check_linear_part")

    u_ref = _ks_run(stepper, model, v0, KS_REF_STEPS)
    u_chk = _ks_run(stepper, model, v0, KS_CHECK_STEPS)
    reference_abs = float(jnp.max(jnp.abs(u_ref)))
    n_finest = round(KS_T / min(KS_DTS))
    n_ops_hint = n_finest * ETDRK4_EVALS * model.ops_per_step()
    floor = PLATEAU_FACTOR * roundoff_atol(n_ops_hint, reference_abs, "float64")
    self_diff = float(jnp.max(jnp.abs(u_chk - u_ref)))
    assert self_diff < floor, f"reference self-difference {self_diff:.3e} not below the order floor {floor:.3e}"

    errs = [float(jnp.max(jnp.abs(_ks_run(stepper, model, v0, round(KS_T / dt)) - u_ref))) for dt in KS_DTS]
    assert_convergence_order(
        KS_DTS,
        errs,
        expected=EXPECTED_ORDER,
        reference_abs=reference_abs,
        label="ETDRK4 Kuramoto-Sivashinsky N=64 T=40",
        n_ops_hint=n_ops_hint,
    )

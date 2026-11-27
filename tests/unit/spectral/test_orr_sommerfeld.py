"""cfdlab.spectral.orr_sommerfeld: Orr-Sommerfeld operator, spectrum and critical point (unit tier, section 9).

Laws checked: the Orr-Sommerfeld equation for plane Poiseuille flow ``U = 1 - y^2`` (Orszag 1971 JFM,
eq. 1; Trefethen 2000, Program 40), ``(U - c)(D^2 - alpha^2) v - U'' v = (D^2 - alpha^2)^2 v / (i alpha Re)``
with clamped walls ``v = Dv = 0``, discretized by Chebyshev collocation with ``v = (1 - y^2) w``: the
discrete operators reproduce the continuous ones exactly on clamped polynomials of degree at most ``n``
(forward error of the matrix-vector product, Higham 2002, Thm 3.5); the pencil ``(A, L)`` has no
infinite eigenvalue because ``L`` is invertible; plane Poiseuille flow is unstable at ``alpha = 1``,
``Re = 1e4`` (above the critical Reynolds number); the critical point is the minimum of the neutral curve,
so the growth rate vanishes there and is negative at neighbouring wavenumbers. No reference-registry
key is used: every expected value is derived in this file, and the comparison with the published
critical Reynolds number belongs to the slow P06-C07 gate test. The functions are forward-only
(section 6: non-symmetric ``eig`` and SciPy root finding), so no ``check_grads``, ``jit`` or retrace
case applies; inputs are static Python numbers, so there is no float32 input to preserve.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.grids.chebyshev import ChebyshevGrid
from cfdlab.spectral.chebyshev import chebyshev_differentiation_matrix
from cfdlab.spectral.orr_sommerfeld import (
    critical_point,
    max_growth,
    orr_sommerfeld_eigenvalues,
    orr_sommerfeld_operator,
)
from cfdlab.testing.tolerances import assert_positive, assert_roundoff

pytestmark = pytest.mark.unit


def _abs_d(n: int) -> list[np.ndarray]:
    """Return ``[I, |D|, |D|^2, |D|^3, |D|^4]`` (absolute values of the first-order matrix, then powers)."""
    d = np.abs(np.asarray(chebyshev_differentiation_matrix(ChebyshevGrid((n,), (-1.0,), (1.0,))), dtype=np.float64))
    out = [np.eye(n + 1)]
    for _ in range(4):
        out.append(out[-1] @ d)
    return out


def _nodes(n: int) -> np.ndarray:
    return np.asarray(ChebyshevGrid((n,), (-1.0,), (1.0,)).coordinates("node")[:, 0], dtype=np.float64)


@pytest.mark.parametrize("n", [8, 12, 16, 24])
def test_operator_exact_on_clamped_quartic(n):
    """Collocation is exact on ``v = (1 - y^2)^2`` (clamped, degree 4 <= n): ``v'''' = 24``, ``v'' = 12 y^2 - 4``.

    ``L v = v'' - alpha^2 v`` and ``A v = U (v'' - alpha^2 v) + 2 v - (24 - 2 alpha^2 v'' + alpha^4 v) / (i alpha Re)``
    on the interior nodes; scale is the term-wise absolute matrix-vector bound built from ``|D|^k``.
    """
    alpha, re = 1.1, 300.0
    a, lap = orr_sommerfeld_operator(n, alpha, re)
    m = n - 1
    assert a.shape == (m, m)
    assert lap.shape == (m, m)
    assert jnp.iscomplexobj(a)
    assert not jnp.iscomplexobj(lap)
    y = _nodes(n)
    yi = y[1:-1]
    v = (1.0 - yi**2) ** 2
    v2 = 12.0 * yi**2 - 4.0
    lap_v = v2 - alpha**2 * v
    a_v = (1.0 - yi**2) * lap_v + 2.0 * v - (24.0 - 2.0 * alpha**2 * v2 + alpha**4 * v) / (1j * alpha * re)
    ad = _abs_d(n)
    w = np.zeros(n + 1)
    w[1:-1] = 1.0 - yi**2  # s v = (1 - y^2) on the interior, zero at the walls
    clamp = (np.abs(1.0 - y**2)[:, None] * ad[4] + 8.0 * np.abs(y)[:, None] * ad[3] + 12.0 * ad[2]) @ w
    s_lap = (ad[2][1:-1, 1:-1] @ v) + alpha**2 * v
    s_a = s_lap + 2.0 * v + (clamp[1:-1] + 2.0 * alpha**2 * (ad[2][1:-1, 1:-1] @ v) + alpha**4 * v) / (alpha * re)
    n_ops = 4 * (n + 1) + 8
    got_l = np.asarray(lap) @ v
    got_a = np.asarray(a) @ v
    assert_roundoff(
        float(np.max(np.abs(got_l - lap_v))),
        scale=float(np.max(s_lap)),
        n_ops=n_ops,
        dtype="float64",
        label=f"os_L_quartic_N{n}",
    )
    assert_roundoff(
        float(np.max(np.abs(got_a - a_v))),
        scale=float(np.max(s_a)),
        n_ops=n_ops,
        dtype="float64",
        label=f"os_A_quartic_N{n}",
    )


def test_operator_laplacian_block_is_d2_interior():
    """``L = D^2 - alpha^2 I`` restricted to interior rows and columns (Trefethen 2000, Program 40), bitwise."""
    n, alpha = 10, 0.7
    _, lap = orr_sommerfeld_operator(n, alpha, 1000.0)
    d2 = np.asarray(chebyshev_differentiation_matrix(ChebyshevGrid((n,), (-1.0,), (1.0,)), order=2))
    expected = d2[1:-1, 1:-1] - alpha**2 * np.eye(n - 1)
    assert np.array_equal(np.asarray(lap), expected)


@pytest.mark.parametrize("n", [16, 60])
def test_orr_sommerfeld_shapes_and_spectrum(n):
    """The pencil ``A v = c L v`` has ``n - 1`` finite eigenvalues (``L`` invertible, no spurious infinite modes).

    Plane Poiseuille flow is linearly unstable at ``alpha = 1``, ``Re = 1e4`` (above critical; Orszag 1971):
    the least-stable mode at N = 60 (the resolution of P06-C07) has ``Im c > 0``. ``max_growth`` is the
    maximum imaginary part of the returned spectrum, bitwise.
    """
    c = orr_sommerfeld_eigenvalues(n, 1.0, 1.0e4)
    assert c.shape == (n - 1,)
    assert c.dtype == jnp.complex128
    assert bool(jnp.all(jnp.isfinite(c)))
    g = max_growth(n, 1.0, 1.0e4)
    assert isinstance(g, float)
    assert g == float(jnp.max(jnp.imag(c)))
    if n == 60:
        assert_positive([g], scale=float(jnp.max(jnp.abs(c))), label="os_unstable_N60")


@pytest.mark.parametrize(("n", "re"), [(16, 2000.0), (32, 1.0e4)])
def test_eigenvalues_backward_stable(n, re):
    """Backward stability of the QR algorithm (Higham 2002, sec. 1.8) for ``M = solve(L, A)``.

    Each ``c`` is an eigenvalue of ``M`` up to a backward error: ``sigma_min(M - c I)`` is at round-off of ``||M||_2``.
    """
    a, lap = orr_sommerfeld_operator(n, 1.0, re)
    mat = np.asarray(jnp.linalg.solve(lap, a))
    c = np.asarray(orr_sommerfeld_eigenvalues(n, 1.0, re))
    smin = max(float(np.linalg.svd(mat - ck * np.eye(n - 1), compute_uv=False)[-1]) for ck in c)
    assert_roundoff(smin, scale=float(np.linalg.norm(mat, 2)), n_ops=n, dtype="float64", label=f"os_backward_N{n}")


def test_critical_point_is_neutral_minimum():
    """Re_c is the minimum of the neutral curve (Orszag 1971 definition of the critical point).

    The growth rate vanishes at (alpha_c, Re_c), is negative at alpha_c +- 0.02 with
    the same Re, and changes sign across Re_c. Values derived, none hard-coded.
    """
    n = 24
    alpha_c, re_c = critical_point(n)
    assert isinstance(alpha_c, float)
    assert isinstance(re_c, float)
    assert 0.98 <= alpha_c <= 1.06
    assert 5000.0 <= re_c <= 7000.0
    c = orr_sommerfeld_eigenvalues(n, alpha_c, re_c)
    assert_roundoff(
        abs(max_growth(n, alpha_c, re_c)),
        scale=float(jnp.max(jnp.abs(c))),
        n_ops=n,
        dtype="float64",
        label="os_neutral_N24",
    )
    assert_positive(
        [
            -max_growth(n, alpha_c - 0.02, re_c),
            -max_growth(n, alpha_c + 0.02, re_c),
            -max_growth(n, alpha_c, 0.99 * re_c),
        ],
        scale=1.0,
        label="os_stable_neighbours_N24",
    )
    assert_positive([max_growth(n, alpha_c, 1.01 * re_c)], scale=1.0, label="os_unstable_above_N24")


@pytest.mark.parametrize(
    ("build", "field"),
    [
        (lambda: orr_sommerfeld_operator(7, 1.0, 100.0), "n"),
        (lambda: orr_sommerfeld_operator(8, 0.0, 100.0), "alpha"),
        (lambda: orr_sommerfeld_operator(8, 1.0, -1.0), "re"),
        (lambda: orr_sommerfeld_eigenvalues(6, 1.0, 100.0), "n"),
        (lambda: max_growth(8, -1.0, 100.0), "alpha"),
        (lambda: critical_point(16, alpha_bounds=(1.06, 0.98)), "alpha_bounds"),
        (lambda: critical_point(16, re_bracket=(7000.0, 5000.0)), "re_bracket"),
        (lambda: critical_point(16, re_bracket=(1000.0, 2000.0)), "re_bracket"),
    ],
    ids=["n_small", "alpha", "re", "eig_n", "growth_alpha", "bounds_order", "bracket_order", "no_sign_change"],
)
def test_invalid_config_raises(build, field):
    """Section 2.2 rules: n < 8; alpha, re <= 0; bracket or bounds not increasing; no sign change over re_bracket."""
    with pytest.raises(ValueError, match=field):
        build()


def test_growth_independent_of_x64():
    """Orszag 1971 critical point search is float64 whatever jax_enable_x64 says (review: eigensolve dtype).

    With x64 disabled, the growth rate at the N = 24 neutral point equals the x64 value bitwise, because the
    eigensolve runs in float64 NumPy; a float32/complex64 eigensolve would move it by far more than its size.
    """
    import jax

    g64 = max_growth(24, 1.02, 5772.0)
    with jax.enable_x64(False):
        g32 = max_growth(24, 1.02, 5772.0)
    assert g32 == g64

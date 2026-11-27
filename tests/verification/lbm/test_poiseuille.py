"""Force-driven Poiseuille channel on D2Q9 with halfway bounce-back walls (criterion P08-C04).

Benchmark: Ginzburg, Verhaeghe and d'Humieres (2008b), Commun. Comput. Phys. 3, 519-581,
doi:10.4208/cicp.2008.v3.p519, section 2.4. For the linear TRT scheme with bounce-back (link distance
``delta = 1/2``), eq. 2.31 gives ``H_eff^2 - H^2 = -4 delta^2 + (16/3) Lambda``, so the computed profile is the
exact parabola shifted uniformly by ``e_pred(Lambda, H) = u_max (16 Lambda / 3 - 1) / H^2``; at the magic value
``Lambda* = 3/16`` the profile is exact. BGK is TRT with ``Lambda = (tau - 1/2)^2`` and converges at order 2.

The magic value and the slip law are derived here with SymPy; the registry entry ``ginzburg_trt_magic`` is read only
to compare against the derived value. Steady states come from ``steady_state`` (6 Newton iterations from the rest
equilibrium) on the ``(2, H)`` grid of amendments 6 and 7 (periodic, uniform axis 0). Round-off scales follow
contract section 8 P08-C04: ``s_u = q s_fwd`` for the velocity error, ``s_fwd`` for the slip-law defect, and
``n_ops = 2 max_row_nnz(J)`` (18 on D2Q9). Fast tier: ``H = 4, 8, 16``; slow: ``H = 32, 64`` (assertions unchanged).
Contract: docs/design/phase-08.md section 8 P08-C04.
"""

import functools
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab.lbm.analysis import steady_state
from cfdlab.lbm.cases import poiseuille_setup
from cfdlab.lbm.lattices import equilibrium
from cfdlab.lbm.models import LBMD2Q9BGK, LBMD2Q9TRT
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.verification

U_MAX = 0.01
FAST_H = (4, 8, 16)
SLOW_H = (32, 64)
MAGIC_TAUS = (0.55, 0.6, 0.8, 1.0, 2.0)
SLIP_CASES = ((0.8, 0.25), (0.6, 0.25), (0.8, 0.09), (0.55, 0.0025), (1.5, 1.0))
BGK_TAUS = (0.6, 0.8, 1.0, 1.5)
N_ITER = 6
LAM, H_SYM, NU_SYM, U_SYM = sp.symbols("Lambda H nu u_max", positive=True)


def _levels():
    """Return the height parametrization: fast levels plain, slow levels marked ``slow``."""
    return [*FAST_H, *(pytest.param(h, marks=pytest.mark.slow) for h in SLOW_H)]


@functools.cache
def _derivation() -> tuple[Any, Any, Any]:
    """Derive ``Lambda*`` from eq. 2.31, its eq. 2.22 form, and the slip ``e_pred(Lambda, H)`` (exact SymPy).

    Returns ``(Lambda* from 2.31, 3 delta^2 / 4 from 2.22, e_pred expression in (L, H, u_max))``.
    """
    lam, h, nu, u_max = LAM, H_SYM, NU_SYM, U_SYM
    delta = sp.Rational(1, 2)
    gap = -4 * delta**2 + sp.Rational(16, 3) * lam  # H_eff^2 - H^2, eq. 2.31 with delta_q = r_q = 1/2
    roots = sp.solve(sp.Eq(gap, 0), lam)
    if len(roots) != 1:
        raise AssertionError(f"eq. 2.31 has {len(roots)} roots in Lambda, expected one: {roots}")
    lam_31 = sp.Rational(roots[0])
    lam_22 = sp.Rational(3, 4) * delta**2
    g = 8 * nu * u_max / h**2  # body force of the parabola with centre-line speed u_max
    e_pred = sp.simplify(g * gap / (8 * nu))  # uniform shift g (H_eff^2 - H^2) / (8 nu)
    return lam_31, lam_22, e_pred


def _magic() -> float:
    return float(_derivation()[0])


def _e_pred(lam: float, height: int) -> float:
    """Predicted uniform slip ``e_pred(Lambda, H)`` evaluated from the SymPy expression."""
    return float(_derivation()[2].subs({LAM: lam, H_SYM: height, U_SYM: U_MAX}))


@functools.cache
def _solve(row: str, height: int, tau: float, magic: float | None) -> tuple[np.ndarray, float, int, int]:
    """Steady channel; return ``(e(y), s_fwd, n_ops, q)`` with ``e = u_x - u_exact`` at every node."""
    cls = {"D2Q9_TRT": LBMD2Q9TRT, "D2Q9_BGK": LBMD2Q9BGK}[row]
    opts = {} if magic is None else {"magic": magic}
    model, params, u_exact = poiseuille_setup(cls, height=height, tau=tau, u_max=U_MAX, **opts)
    shape = model.shape
    f0 = equilibrium(model.lattice, jnp.ones(shape), jnp.zeros((*shape, model.lattice.d)))
    ss = steady_state(model, f0, params, max_iter=N_ITER)
    u = np.asarray(model.velocity(ss.f, params))[..., 0]
    e = u - u_exact[None, :]
    return e.ravel(), ss.forward_scale, 2 * ss.max_row_nnz, model.lattice.q


def test_magic_value_is_derived():
    """Ginzburg et al. 2008b eqs. 2.31 and 2.22 at delta = 1/2: Lambda* = 3/16, and the slip vanishes there.

    The derived value is compared with the registry entry ``ginzburg_trt_magic`` (round-off, one operation).
    """
    lam_31, lam_22, e_pred = _derivation()
    assert lam_31 == sp.Rational(3, 16)
    assert lam_22 == lam_31
    assert sp.simplify(e_pred - U_SYM * (sp.Rational(16, 3) * LAM - 1) / H_SYM**2) == 0
    assert sp.simplify(e_pred.subs(LAM, lam_31)) == 0
    ref = reference("ginzburg_trt_magic")
    assert_roundoff(
        abs(float(ref.value) - float(lam_31)), scale=float(lam_31), n_ops=1, dtype="float64", label="magic_vs_registry"
    )


@pytest.mark.parametrize("height", _levels())
@pytest.mark.parametrize("tau", MAGIC_TAUS)
def test_trt_magic_exact(tau, height):
    """TRT with Lambda* = 3/16 and halfway bounce-back reproduces the Poiseuille parabola to round-off (eq. 2.31)."""
    e, s_fwd, n_ops, q = _solve("D2Q9_TRT", height, tau, _magic())
    assert_roundoff(
        float(np.max(np.abs(e))), scale=q * s_fwd, n_ops=n_ops, dtype="float64", label=f"magic_H{height}_tau{tau}"
    )


@pytest.mark.parametrize("height", _levels())
@pytest.mark.parametrize(("tau", "lam"), SLIP_CASES)
def test_slip_law(tau, lam, height):
    """TRT at fixed Lambda: the profile error is the uniform slip u_max (16 Lambda / 3 - 1) / H^2 (eq. 2.31).

    Negative control: for Lambda = 1/4 the magic-exactness assertion fails (the slip is far above round-off).
    """
    e, s_fwd, n_ops, q = _solve("D2Q9_TRT", height, tau, lam)
    pred = _e_pred(lam, height)
    tag = f"H{height}_tau{tau}_L{lam}"
    assert_roundoff(float(np.max(np.abs(e - pred))), scale=s_fwd, n_ops=n_ops, dtype="float64", label=f"slip_{tag}")
    assert_roundoff(float(np.max(e) - np.min(e)), scale=s_fwd, n_ops=n_ops, dtype="float64", label=f"uniform_{tag}")
    if lam == 0.25:
        with pytest.raises(ToleranceError):
            assert_roundoff(
                float(np.max(np.abs(e))), scale=q * s_fwd, n_ops=n_ops, dtype="float64", label=f"neg_magic_{tag}"
            )


@pytest.mark.parametrize(
    "levels", [pytest.param(FAST_H, id="fast"), pytest.param(FAST_H + SLOW_H, id="full", marks=pytest.mark.slow)]
)
@pytest.mark.parametrize("tau", BGK_TAUS)
def test_bgk_order_two(tau, levels):
    """BGK with halfway bounce-back converges at order 2 in 1/H (its slip is e_pred at Lambda = (tau - 1/2)^2)."""
    solved = [_solve("D2Q9_BGK", height, tau, None) for height in levels]
    errs = [float(np.max(np.abs(e))) for e, _, _, _ in solved]
    n_ops = max(n for _, _, n, _ in solved)
    hs = [1.0 / h for h in levels]
    assert_convergence_order(
        hs, errs, expected=2.0, reference_abs=U_MAX, n_ops_hint=n_ops, label=f"bgk_order_tau{tau}_{len(levels)}lv"
    )

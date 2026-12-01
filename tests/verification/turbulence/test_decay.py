"""P10-C01 homogeneous decay: SymPy-derived power-law exponents and their RK4 convergence (section 8).

Homogeneous isotropic decay of a two-equation closure (docs/design/phase-10.md sections 3.2 and 3.3):
k-epsilon ``dk/dt = -eps``, ``deps/dt = -C_e2 eps^2 / k``; k-omega ``dk/dt = -beta* k omega``,
``domega/dt = -beta omega^2``. Both have the power-law solution ``k = k0 (1 + t / t0)^(-n)``, derived here with
SymPy (rule 1): ``n = 1 / (C_e2 - 1)``, ``t0 = n k0 / eps0`` (Pope 2000 section 10.4) and ``n = beta* / beta``,
``t0 = 1 / (beta omega0)`` (Wilcox 2008). The measured exponent of the RK4 solution converges to ``n`` at order 4.

Reference keys ``pope2000_keps_decay`` and ``wilcox2006_komega`` are read only through ``reference(key)`` at the
end of ``test_exponent_derivation``, after every derived assertion, so the test raises ``UnverifiedReference``
while the keys are UNVERIFIED (C01 reference-blocked, Q3). The convergence test uses the derived ``n`` only.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from cfdlab import registry
from cfdlab.core.interfaces import SolverEntry
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff
from cfdlab.time.explicit import RK4
from cfdlab.turbulence.rans.decay import AbstractHomogeneousDecay, KEpsilonDecay, KOmega2006Decay, SSTDecay
from cfdlab.turbulence.rans.k_omega_sst import KOmegaSST

pytestmark = pytest.mark.verification

T, K0, Q0, T0 = sp.symbols("t k0 q0 t0", positive=True)
N = sp.Symbol("n", positive=True)
C_E2, BETA, BETA_STAR = sp.symbols("C_e2 beta beta_star", positive=True)

DTS = (0.2, 0.1, 0.05, 0.025)  # section 8; dt = 0.4 is pre-asymptotic and not a level
T1, T2 = 1.2, 4.0
OPS_PER_STEP = 4 * 8  # RK4 stages times flops per rate (section 3.3)
N_OPS_HINT = round(T2 / DTS[-1]) * OPS_PER_STEP  # 160 * 32 = 5120
EXPONENT_N_OPS = 4

BETA_NAME = {"sst": "beta_2", "sst_inner": "beta_1", "komega2006": "beta_0"}  # beta of each k-omega decay
EXPECTED_ROWS = frozenset({"rans0d.decay.keps.rk4", "rans0d.decay.sst.rk4", "rans0d.decay.komega2006.rk4"})


def _keps_derivation() -> tuple[sp.Expr, sp.Expr]:
    """Return ``(n, t0)`` solving the k-epsilon decay with ``k = k0 (1 + t / t0)^(-n)``, ``eps = -dk/dt``."""
    k = K0 * (1 + T / T0) ** (-N)
    eps = -sp.diff(k, T)
    residual = sp.simplify((sp.diff(eps, T) + C_E2 * eps**2 / k) / (eps**2 / k))
    (n_sol,) = sp.solve(sp.Eq(residual, 0), N)
    (t0_sol,) = sp.solve(sp.Eq(eps.subs(T, 0), Q0), T0)
    return sp.simplify(n_sol), sp.simplify(t0_sol)


def _komega_derivation() -> tuple[sp.Expr, sp.Expr]:
    """Return ``(n, t0)`` solving the k-omega decay with ``omega = 1 / (beta (t + t0))``, ``k = k0 (1 + t/t0)^(-n)``."""
    omega = 1 / (BETA * (T + T0))
    assert sp.simplify(sp.diff(omega, T) + BETA * omega**2) == 0
    k = K0 * (1 + T / T0) ** (-N)
    residual = sp.simplify((sp.diff(k, T) + BETA_STAR * k * omega) / (k * omega))
    (n_sol,) = sp.solve(sp.Eq(residual, 0), N)
    (t0_sol,) = sp.solve(sp.Eq(omega.subs(T, 0), Q0), T0)
    return sp.simplify(n_sol), sp.simplify(t0_sol)


def _coeff(c: object, name: str) -> float:
    return float(getattr(c, name))


def _check_exponent(model: AbstractHomogeneousDecay, n_sym: sp.Expr, subs: dict[sp.Symbol, str], label: str) -> float:
    """Assert the symbolic ``n`` at the default coefficients equals ``model.exact_exponent(c)``; return it."""
    c = model.closure.default_coefficients()
    n_val = float(n_sym.subs({sym: _coeff(c, name) for sym, name in subs.items()}))
    got = float(model.exact_exponent(c))
    assert_roundoff(abs(got - n_val), scale=n_val, n_ops=EXPONENT_N_OPS, dtype="float64", label=label)
    return n_val


@pytest.mark.reference_blocked  # pope2000_keps_decay, wilcox2006_komega UNVERIFIED (BLOCKERS.md P10-C01)
@pytest.mark.parametrize("closure", ["keps", "komega"])
def test_exponent_derivation(closure: str, record_property: Any) -> None:
    """Homogeneous-decay power law (Pope 2000 section 10.4; Wilcox 2008): SymPy-derived ``n`` and ``t0``.

    k-epsilon: ``n = 1 / (C_e2 - 1)``, ``t0 = n k0 / eps0``; k-omega: ``n = beta* / beta``,
    ``t0 = 1 / (beta omega0)``. The symbolic ``n`` at each closure's default coefficients equals
    ``exact_exponent``; then the derived value is compared with ``reference(key)`` (rule 1).
    """
    if closure == "keps":
        n_sym, t0_sym = _keps_derivation()
        assert sp.simplify(n_sym - 1 / (C_E2 - 1)) == 0
        assert sp.simplify(t0_sym.subs(N, n_sym) - n_sym * K0 / Q0) == 0
        n_ref = _check_exponent(KEpsilonDecay(), n_sym, {C_E2: "C_e2"}, "keps_exponent")
        key = "pope2000_keps_decay"
    else:
        n_sym, t0_sym = _komega_derivation()
        assert sp.simplify(n_sym - BETA_STAR / BETA) == 0
        assert sp.simplify(t0_sym - 1 / (BETA * Q0)) == 0
        for blend, beta_name in (("outer", "beta_2"), ("inner", "beta_1")):
            n_b = _check_exponent(
                SSTDecay(KOmegaSST(blend)), n_sym, {BETA_STAR: "beta_star", BETA: beta_name}, f"sst_{blend}_exponent"
            )
            record_property(f"n_sst_{blend}", n_b)
        n_ref = _check_exponent(
            KOmega2006Decay(), n_sym, {BETA_STAR: "beta_star", BETA: "beta_0"}, "komega2006_exponent"
        )
        key = "wilcox2006_komega"
    record_property("n_derived", n_ref)
    ref = reference(key)
    assert_roundoff(abs(float(ref.value) - n_ref), scale=n_ref, n_ops=EXPONENT_N_OPS, dtype="float64", label=key)


def _decay_rows() -> tuple[SolverEntry, ...]:
    return tuple(e for e in registry.select(family="rans") if e.metadata.key.startswith("rans0d.decay."))


def test_decay_rows_are_the_expected_set() -> None:
    """Row selection (Phase 03 pattern): ``select(family="rans")`` with prefix ``rans0d.decay.`` is the three rows."""
    assert frozenset(e.metadata.key for e in _decay_rows()) == EXPECTED_ROWS


def _model(case: str) -> AbstractHomogeneousDecay:
    """Return the registry row's model, or the test-built ``SSTDecay(KOmegaSST("inner"))``."""
    if case == "sst_inner":
        return SSTDecay(KOmegaSST("inner"))
    (entry,) = (e for e in _decay_rows() if e.metadata.key == f"rans0d.decay.{case}.rk4")
    model = entry.factory()
    assert isinstance(model, AbstractHomogeneousDecay)
    return model


def _advance(
    model: AbstractHomogeneousDecay, s: jax.Array, dt: float, n_steps: int, params: dict[str, object]
) -> jax.Array:
    """Advance ``n_steps`` classical RK4 steps (the system is autonomous, so ``t`` is passed as ``i dt``)."""
    stepper = RK4()

    def body(i: jax.Array, s: jax.Array) -> jax.Array:
        return stepper.step(model, s, None, i * dt, dt, params)[0]

    return jax.lax.fori_loop(0, n_steps, body, s)


def _measured_exponent(model: AbstractHomogeneousDecay, s0: jax.Array, dt: float, t0: float) -> float:
    """Return ``n_h = -ln(k(t2) / k(t1)) / ln((t2 + t0) / (t1 + t0))`` of the RK4 solution at step ``dt``."""
    n1, n2 = round(T1 / dt), round(T2 / dt)  # integer step counts at every level (6, 20 at dt 0.2)
    params: dict[str, object] = {"coeffs": model.closure.default_coefficients()}
    s1 = _advance(model, s0, dt, n1, params)
    s2 = _advance(model, s1, dt, n2 - n1, params)
    return -float(np.log(float(s2[0]) / float(s1[0]))) / float(np.log((T2 + t0) / (T1 + t0)))


@pytest.mark.parametrize("case", ["keps", "sst", "sst_inner", "komega2006"])
def test_decay_exponent_converges(case: str, record_property: Any) -> None:
    """RK4 (order 4, Hairer et al. 1993) on homogeneous decay: the measured exponent ``n_h`` converges to ``n``.

    ``n`` is the SymPy-derived exponent (``exact_exponent``), never a registry value; ``t0 = n k0 / eps0``
    (k-epsilon) or ``1 / (beta omega0)`` (k-omega) from the same derivation; ``|n_h - n| = O(dt^4)``.
    """
    model = _model(case)
    c = model.closure.default_coefficients()
    n = float(model.exact_exponent(c))
    if case == "keps":
        k0, q0 = 1.0, 1.0
        t0 = n * k0 / q0
    else:
        k0, q0 = 1.0, 1.0 / 0.09
        t0 = 1.0 / (_coeff(c, BETA_NAME[case]) * q0)
    s0 = jnp.asarray([k0, q0], dtype=jnp.float64)
    errs = [abs(_measured_exponent(model, s0, dt, t0) - n) for dt in DTS]
    record_property("n", n)
    record_property("errs", errs)
    assert_convergence_order(
        DTS, errs, expected=float(RK4.order), reference_abs=n, label=f"decay_{case}", n_ops_hint=N_OPS_HINT
    )

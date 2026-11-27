"""P11-C02: two closed-form adjoints, each derived here (contract docs/design/phase-11.md section 8 P11-C02).

Mass sensitivity. A conservative scheme preserves the mass functional ``M(s) = <m, s>``, so
``M(Phi_T(s0)) = M(s0)`` for every ``s0`` and the adjoint of the rollout maps ``m`` to itself:
``grad_{s0} M_c(Phi_T(s0)) = m`` in component ``c`` and zero in every other component. For a finite-volume
scheme ``m`` is the vector of cell volumes (``grid.measure("cell")``, LeVeque 2002 section 4.1); for nodal DG it is
the quadrature measure of each node (``mesh.measure("dof")``). Rows (Q6): every ``fv1d.*`` and ``dg*`` row
claiming ``conservation`` and declaring ``vjp_checkpointed`` (7 fv1d and 3 dg rows; each Euler component
separately). Negative control: ``ViscousBurgers1D`` (non-conservative upwind form) breaks the identity.

Heat-kernel adjoint. For ``u_t = nu u_xx`` periodic on ``[0, 2 pi)``, ``J(u0) = u(x_j, T)`` has gradient
``h G(x_i - x_j, T)`` with ``G`` the periodic heat kernel (Evans 2010 section 2.3, periodized). The discrete
(64-node, ETDRK4) adjoint is exactly the truncated Fourier series of ``G`` (modes ``|k| <= 32``, the Nyquist cosine
once); the method of images ``G = sum_m (4 pi nu T)^{-1/2} exp(-(r - 2 pi m)^2 / (4 nu T))`` (Poisson summation)
gives the continuous kernel. They differ by the derived aliasing tail
``t(T) = (e^{-nu 32^2 T} + 2 sum_{k > 32} e^{-nu k^2 T}) / 64``, attained at ``r = 0``.

Every case comes from ``cfdlab.registry.admodes.require_ad_mode``. Round-off assertions use
``n_ops = n_steps * ops_per_step`` (plus ``2 * 64`` for the rfft and irfft of the heat-kernel objective, plus the
number of tail terms summed in ``test_heat_kernel_tail``). No reference-registry key is used.

References
----------
- Evans, L. C. (2010). Partial Differential Equations, 2nd ed. AMS. https://doi.org/10.1090/gsm/019
- Griewank, A. and Walther, A. (2008). Evaluating Derivatives, 2nd ed. SIAM.
  https://doi.org/10.1137/1.9780898717761
- LeVeque, R. J. (2002). Finite Volume Methods for Hyperbolic Problems. Cambridge University Press.
  https://doi.org/10.1017/CBO9780511791253
"""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.adjoint.realview import flatten_real
from cfdlab.adjoint.taylor import case_rollout
from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.ad import rollout_objective
from cfdlab.testing.fixtures import ViscousBurgers1D
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_array_roundoff,
    assert_roundoff,
    unit_roundoff,
)
from cfdlab.time.explicit import RK4
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.ad

F64 = jnp.float64
DT = "float64"  # dtype name for cfdlab.testing.tolerances
N_COMPONENTS = {"euler1d": 3}  # conserved components per equation set; 1 otherwise (checked against the case)
# euler1d reverse compile measured 12 to 25 s per component (step 16, loaded); idle re-timing 2026-11-24 (gates.md
# quiet window): every euler1d case under 10 s, this one kept slow for the file's 60 s fast budget
SLOW_IDS = frozenset({"fv1d.euler.hllc.weno5z.ssprk3-c0"})


def _mass_rows() -> list[Any]:
    """Q6 selection: fv1d.* and dg* rows claiming ``conservation`` with ``vjp_checkpointed``."""
    return [
        e
        for e in registry.select(ad_mode="vjp_checkpointed", invariant="conservation")
        if e.metadata.key.startswith(("fv1d.", "dg"))
    ]


def _mass_params() -> list[Any]:
    return [
        pytest.param(
            e,
            c,
            id=f"{e.metadata.key}-c{c}",
            marks=(pytest.mark.slow,) if f"{e.metadata.key}-c{c}" in SLOW_IDS else (),
        )
        for e in _mass_rows()
        for c in range(N_COMPONENTS.get(e.metadata.equations, 1))
    ]


def test_mass_rows_counted() -> None:
    """Q6 selection count: 7 fv1d and 3 dg reverse conservative rows (no row drops out silently)."""
    keys = [e.metadata.key for e in _mass_rows()]
    n_fv = sum(k.startswith("fv1d.") for k in keys)
    n_dg = sum(k.startswith("dg") for k in keys)
    print(f"mass-sensitivity rows: {n_fv} fv1d, {n_dg} dg: {keys}")
    assert (n_fv, n_dg) == (7, 3), keys


@pytest.mark.parametrize(("entry", "c"), _mass_params())
def test_mass_sensitivity(entry: Any, c: int) -> None:
    """Adjoint of a conservative scheme preserves the mass functional: ``grad M_c(Phi_T(s0)) = m e_c``."""
    case = require_ad_mode(entry, "vjp_checkpointed")
    model: Any = case.model
    assert model.conserved_totals(case.state0).shape == (N_COMPONENTS.get(entry.metadata.equations, 1),)
    if entry.metadata.key.startswith("fv1d."):
        measure = model.scheme.grid.measure("cell")
    else:
        measure = model.operator.mesh.measure("dof")
    phi, x0 = case_rollout(case, True)
    _, unflatten = flatten_real(case.state0)

    def mass(x: Any) -> Any:
        return model.conserved_totals(unflatten(phi(x)))[c]

    g = unflatten(jax.jit(jax.grad(mass))(x0))
    expected = jnp.zeros_like(case.state0).at[..., c].set(measure)
    assert g.shape == expected.shape
    n_ops = case.n_steps * model.ops_per_step()
    assert_array_roundoff(g, expected, n_ops=n_ops, dtype=DT, label=f"mass sensitivity {entry.metadata.key} c{c}")


def test_mass_sensitivity_detects_nonconservative() -> None:
    """Negative control: a non-conservative scheme breaks the mass-sensitivity identity.

    The upwind ``ViscousBurgers1D`` form does not preserve ``h sum u``, so its adjoint does not map ``h`` to ``h``.
    """
    n = 64
    model = ViscousBurgers1D(n=n)
    h = model.length / n
    x = jnp.arange(n, dtype=DT) * h
    u0 = 1.0 + 0.5 * jnp.sin(x)
    params = {"nu": jnp.asarray(0.05, F64)}
    n_steps = 16
    g_snap = math.gcd(n_steps, 4)

    def mass(u: Any) -> Any:
        final, _ = integrate(
            model,
            RK4(),
            u,
            t0=0.0,
            dt=1e-3,
            n_snapshots=g_snap,
            recorder=SnapshotRecorder((), n_steps // g_snap),
            params=params,
            checkpoint_inner=True,
        )
        return h * jnp.sum(final)

    g = jax.jit(jax.grad(mass))(u0)
    expected = jnp.full((n,), h, F64)
    defect = float(jnp.max(jnp.abs(g - expected)))
    print(f"ViscousBurgers1D mass-sensitivity defect {defect:.3e} (h = {h:.4e})")
    with pytest.raises(ToleranceError):
        assert_array_roundoff(
            g, expected, n_ops=n_steps * model.ops_per_step(), dtype=DT, label="nonconservative mass sensitivity"
        )


# Heat kernel: spectral.burgers1d with b = 0 is u_t = nu u_xx on 64 nodes.
N_HEAT = 64
NU = 0.02
J_NODE = 21
FOURIER_CASES = [(2.0, 40), (0.5, 10), (0.05, 5)]  # (T, steps)
TAIL_CASES = [(0.5, 10), (0.05, 5)]
FLAGS = [pytest.param(True, id="checkpointed"), pytest.param(False, id="unrolled")]


def _heat_gradient(t_final: float, steps: int, flag: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(g, r, n_ops)``: ``g = grad_{u0} u(x_j, T)`` through ETDRK4, ``r_i = x_i - x_j``."""
    entry = registry.get("spectral.burgers1d")
    case = require_ad_mode(entry, "vjp_checkpointed" if flag else "vjp_unrolled")
    model: Any = entry.factory(n=N_HEAT, nu=NU, b=0.0)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    g_snap = math.gcd(steps, 4)
    objective = rollout_objective(
        model,
        stepper,
        t_final / steps,
        g_snap,
        steps // g_snap,
        case.params,
        to_state=jnp.fft.rfft,
        qoi=lambda s: jnp.fft.irfft(s, n=N_HEAT)[J_NODE],
        checkpoint_inner=flag,
    )
    x = np.arange(N_HEAT) * (2.0 * np.pi / N_HEAT)
    u0 = jnp.asarray(1.0 + np.sin(x))
    g = np.asarray(jax.jit(jax.grad(objective))(u0))
    assert g.shape == (N_HEAT,)
    return g, x - x[J_NODE], steps * model.ops_per_step() + 2 * N_HEAT


def _fourier_kernel(r: np.ndarray, t_final: float) -> np.ndarray:
    """Discrete kernel ``(1 + 2 sum_{k=1}^{31} e^{-nu k^2 T} cos(k r) + e^{-nu 32^2 T} cos(32 r)) / 64``."""
    k = np.arange(1, N_HEAT // 2)[:, None]
    series = 2.0 * np.sum(np.exp(-NU * k**2 * t_final) * np.cos(k * r), axis=0)
    nyquist = np.exp(-NU * (N_HEAT // 2) ** 2 * t_final) * np.cos(N_HEAT // 2 * r)
    return (1.0 + series + nyquist) / N_HEAT


def _image_kernel(r: np.ndarray, t_final: float) -> np.ndarray:
    """``h sum_{m=-3}^{3} (4 pi nu T)^{-1/2} exp(-(r - 2 pi m)^2 / (4 nu T))`` (method of images)."""
    h = 2.0 * np.pi / N_HEAT
    four_nu_t = 4.0 * NU * t_final
    images = sum(np.exp(-((r - 2.0 * np.pi * m) ** 2) / four_nu_t) for m in range(-3, 4))
    return h * images / np.sqrt(np.pi * four_nu_t)


def _aliasing_tail(t_final: float) -> tuple[float, int]:
    """Return ``(t(T), n_terms)``: ``t = (e^{-nu 32^2 T} + 2 sum_{k>32} e^{-nu k^2 T}) / 64``.

    The sum runs over ``k = 33, 34, ...`` until ``e^{-nu k^2 T} < u t`` (the terms then fall below round-off
    of the running total); ``n_terms`` counts the terms actually summed.
    """
    u = unit_roundoff(DT)
    half = N_HEAT // 2
    total = math.exp(-NU * half**2 * t_final) / N_HEAT
    k, n_terms = half + 1, 0
    while (term := math.exp(-NU * k * k * t_final)) >= u * total:
        total += 2.0 * term / N_HEAT
        k += 1
        n_terms += 1
    return total, n_terms


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize(("t_final", "steps"), FOURIER_CASES, ids=[f"T{t}" for t, _ in FOURIER_CASES])
def test_heat_kernel_fourier(t_final: float, steps: int, flag: bool) -> None:
    """Heat-kernel adjoint, exact for the discretization (Evans 2010 section 2.3).

    ``g`` equals the 64-mode Fourier series of ``h G``: ETDRK4 is exact for a linear diagonal problem.
    """
    g, r, n_ops = _heat_gradient(t_final, steps, flag)
    assert_array_roundoff(g, _fourier_kernel(r, t_final), n_ops=n_ops, dtype=DT, label=f"heat Fourier T={t_final}")


@pytest.mark.parametrize("flag", FLAGS)
def test_heat_kernel_images(flag: bool) -> None:
    """Heat-kernel adjoint equals the continuous periodic kernel (method of images, Poisson summation).

    At ``T = 2`` the aliasing tail ``e^{-nu 32^2 T} = 1.6e-18`` is below round-off; kernel mass ``sum g = 1``.
    """
    t_final, steps = FOURIER_CASES[0]
    g, r, n_ops = _heat_gradient(t_final, steps, flag)
    tail, _ = _aliasing_tail(t_final)
    assert tail < unit_roundoff(DT) * float(np.max(np.abs(g)))
    assert_array_roundoff(g, _image_kernel(r, t_final), n_ops=n_ops, dtype=DT, label="heat images T=2")
    assert_roundoff(
        float(np.sum(g)) - 1.0, scale=float(np.sum(np.abs(g))), n_ops=n_ops + N_HEAT, dtype=DT, label="kernel mass"
    )


@pytest.mark.parametrize(("t_final", "steps"), TAIL_CASES, ids=[f"T{t}" for t, _ in TAIL_CASES])
def test_heat_kernel_tail(t_final: float, steps: int) -> None:
    """Discrete minus continuous heat-kernel adjoint is the derived aliasing tail.

    ``g - h G = -(e^{-nu 32^2 T} cos(32 r) + 2 sum_{k>32} e^{-nu k^2 T} cos(k r)) / 64``, so
    ``max_i |g_i - h G_i| <= t(T)`` with equality at ``r = 0``.
    """
    tail, n_terms = _aliasing_tail(t_final)
    print(f"t({t_final}) = {tail:.10e} from {n_terms} tail terms")
    for flag in (True, False):
        g, r, n_ops = _heat_gradient(t_final, steps, flag)
        n_ops += n_terms
        h_g = _image_kernel(r, t_final)
        diff = np.abs(g - h_g)
        # why: amendment 15, the scale is the summed magnitude of the cancelling terms (section 2.2), not t(T)
        scale = float(np.max(np.abs(g) + np.abs(h_g)))
        assert r[J_NODE] == 0.0
        assert_roundoff(
            max(0.0, float(np.max(diff)) - tail), scale=scale, n_ops=n_ops, dtype=DT, label=f"tail bound T={t_final}"
        )
        assert_roundoff(
            float(diff[J_NODE]) - tail, scale=scale, n_ops=n_ops, dtype=DT, label=f"tail at r=0 T={t_final}"
        )

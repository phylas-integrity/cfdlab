"""Exact resolution of stationary contacts and the Harten entropy fix (criterion P03-C05).

A stationary contact (``v = 0``, equal pressure, a density jump) is a steady weak solution of the Euler
equations. Fluxes that resolve the contact wave (HLLC, Toro, Spruce and Speares 1994; Roe 1981) return the
physical flux ``(0, p, 0)`` on both sides, so the discrete state stays fixed to round-off with any
reconstruction of the primitive variables; Rusanov and HLL add dissipation on the contact and smear it
(negative control). Roe's linearization satisfies Rankine-Hugoniot exactly, so a stationary expansion shock
(an entropy-violating weak solution, Rankine-Hugoniot with speed 0, ``lam~_1 = 0``) is kept by Roe without an
entropy fix; the Harten (1983) fix ``|lam|_fix = (lam^2 + delta^2)/(2 delta)`` for ``|lam| < delta`` on the
genuinely nonlinear fields opens it into a rarefaction, whose largest neighbour jump decays like ``h``. The
expansion shock is built in the test from the normal-shock relations at ``M = 2`` (Anderson 2003):
``rho_2/rho_1 = (gamma + 1) M^2/((gamma - 1) M^2 + 2)``, ``p_2/p_1 = 1 + 2 gamma (M^2 - 1)/(gamma + 1)``,
``v_2 = v_1 rho_1/rho_2``, with the subsonic state ``2`` on the left of the supersonic state ``1``.

The contract is docs/design/phase-03.md, section 10 P03-C05. No reference-registry key is used.

References
----------
- Roe, P. L. (1981), Approximate Riemann solvers, parameter vectors, and difference schemes, Journal of
  Computational Physics 43, 357-372. doi:10.1016/0021-9991(81)90128-5
- Harten, A. (1983), High resolution schemes for hyperbolic conservation laws, Journal of Computational
  Physics 49, 357-393. doi:10.1016/0021-9991(83)90136-5
- Toro, E. F., Spruce, M. and Speares, W. (1994), Restoration of the contact surface in the HLL-Riemann
  solver, Shock Waves 4, 25-34. doi:10.1007/BF01414629
- Toro, E. F. (2009), Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer.
  doi:10.1007/b79761
"""

import functools
import math
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import Extrapolate, GhostBC
from cfdlab.core.interfaces import AbstractModel, SnapshotRecorder, SolverMetadata
from cfdlab.fv.laws import AbstractConservationLaw, Burgers, Euler1D
from cfdlab.fv.reconstruction.constant import AbstractReconstruction, PiecewiseConstant
from cfdlab.fv.reconstruction.limiters import Minmod
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.reconstruction.weno import WENO5Z
from cfdlab.fv.riemann.exact import N_ITER, RTOL, exact_star_state
from cfdlab.fv.riemann.fluxes import HLL, HLLC, AbstractNumericalFlux, Roe, Rusanov
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_convergence_order, assert_roundoff, roundoff_atol
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

DTYPE = "float64"
GAMMA = 1.4
EULER = Euler1D(GAMMA)
NEGATIVE_CONTROL_FACTOR = 1000
HARTEN_DELTA = 0.5
CONTACT_N = 100
CONTACT_STEPS = 100
CONTACT_CFL = 0.4  # dt = 0.4 h / max c
MACH = 2.0
SHOCK_T_END = 0.1
SHOCK_CFL = 0.5
SHOCK_N_NOFIX = 400
SHOCK_LEVELS = (200, 400, 800, 1600)
SHOCK_JUMP = 5.0 / 3.0  # rho_2 - rho_1 = 8/3 - 1 at M = 2, gamma = 1.4
BURGERS_T_END = 0.5
BURGERS_CFL = 0.5  # dt = 0.5 h
BURGERS_LEVELS = (400, 800, 1600, 3200)
BURGERS_JUMP = 2.0
FLUXES: dict[str, AbstractNumericalFlux] = {
    "hllc": HLLC(),
    "roe": Roe("none"),
    "roe_harten": Roe("harten", delta=HARTEN_DELTA),
    "rusanov": Rusanov(),
    "hll": HLL(),
}
RECONS: dict[str, AbstractReconstruction] = {
    "pc": PiecewiseConstant(),
    "muscl_minmod": MUSCL(Minmod()),
    "weno5z": WENO5Z(1e-40, 1),
}


class _LocalFV1D(AbstractModel[Any]):
    """Test-local finite-volume model over ``FiniteVolume1D`` (not a registry row)."""

    metadata: ClassVar[SolverMetadata] = SolverMetadata(
        key="local.fv1d.contact_entropy.ssprk3",
        family="fv",
        equations="euler1d",
        ad_modes=frozenset({"jvp"}),
        space_order=1,
        time_order=3,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )
    scheme: FiniteVolume1D

    def explicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s: Any, t: Any, params: Any) -> Any:
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Any, params: Any) -> Any:
        return self.scheme.h / self.scheme.max_wave_speed(s)

    def conserved_totals(self, s: Any) -> Any:
        return self.scheme.totals(s)

    def ops_per_step(self) -> int:
        return self.scheme.ops_per_step()


def _model(
    law: AbstractConservationLaw,
    recon: AbstractReconstruction,
    flux: AbstractNumericalFlux,
    n: int,
    span: tuple[float, float],
) -> _LocalFV1D:
    """Return ``FiniteVolume1D`` with ``Extrapolate`` sides; primitive variables for Euler, conservative otherwise."""
    return _LocalFV1D(
        scheme=FiniteVolume1D(
            law=law,
            reconstruction=recon,
            flux=flux,
            grid=UniformGrid(shape=(n,), lower=(span[0],), upper=(span[1],), halo=recon.halo),
            bc=GhostBC(rules=((Extrapolate(), Extrapolate()),), order=2),
            variables="primitive" if isinstance(law, Euler1D) else "conservative",
        )
    )


def _run(model: _LocalFV1D, u0: jax.Array, dt: float, n_steps: int) -> np.ndarray:
    """Return the state after ``n_steps`` SSPRK3 steps of ``dt`` through ``integrate``."""

    @jax.jit
    def go(u: jax.Array) -> jax.Array:
        s, _ = integrate(
            model,
            SSPRK3(),
            u,
            t0=0.0,
            dt=dt,
            n_snapshots=1,
            recorder=SnapshotRecorder((), every=n_steps),
            params={},
            checkpoint_inner=False,
        )
        return s

    return np.asarray(go(u0))


def _centers(n: int, span: tuple[float, float]) -> jax.Array:
    h = (span[1] - span[0]) / n
    return span[0] + (jnp.arange(n, dtype=jnp.float64) + 0.5) * h


def _contact_state() -> jax.Array:
    """Conservative stationary contact: ``rho = 1 | 0.1`` at ``x = 1/2``, ``v = 0``, ``p = 1`` on 100 cells."""
    x = _centers(CONTACT_N, (0.0, 1.0))
    rho = jnp.where(x < 0.5, 1.0, 0.1)
    return EULER.from_primitive(jnp.stack([rho, jnp.zeros_like(x), jnp.ones_like(x)], axis=-1))


@functools.cache
def _contact_defect(flux: str, recon: str) -> tuple[float, float, int]:
    """Return ``(max |u - u0|, max |u0|, n_ops)`` after 100 steps of ``dt = 0.4 h / max c``."""
    model = _model(EULER, RECONS[recon], FLUXES[flux], CONTACT_N, (0.0, 1.0))
    u0 = _contact_state()
    dt = CONTACT_CFL * model.scheme.h / float(jnp.max(EULER.sound_speed(u0)))
    u = _run(model, u0, dt, CONTACT_STEPS)
    assert np.all(np.isfinite(u)), f"{flux}/{recon}: non-finite state"
    return float(np.max(np.abs(u - np.asarray(u0)))), float(jnp.max(jnp.abs(u0))), CONTACT_STEPS * model.ops_per_step()


@pytest.mark.parametrize("recon", list(RECONS))
@pytest.mark.parametrize("flux", ["hllc", "roe", "roe_harten"])
def test_stationary_contact_exact(flux: str, recon: str) -> None:
    """Exact stationary contact: HLLC (Toro, Spruce and Speares 1994) and Roe (Roe 1981) resolve it.

    Law: ``rho = 1 | 0.1``, ``v = 0``, ``p = 1`` is a steady weak solution and these fluxes return ``(0, p, 0)``
    on both sides of it. Primitive reconstruction, 100 cells, ``Extrapolate``, 100 SSPRK3 steps:
    ``assert_roundoff(max |u - u0|, scale = max |u0| = 2.5, n_ops = 100 x ops_per_step)``. No reference key.
    """
    defect, scale, n_ops = _contact_defect(flux, recon)
    assert_roundoff(defect, scale=scale, n_ops=n_ops, dtype=DTYPE, label=f"{flux}/{recon} stationary contact")


@pytest.mark.parametrize("flux", ["rusanov", "hll"])
def test_contact_diffused_by_rusanov_hll(flux: str) -> None:
    """Negative control: Rusanov and HLL have no contact wave and smear the stationary contact (Toro 2009, ch. 10).

    Law: their dissipation ``S (u_R - u_L)/2`` (or the HLL average) is nonzero across a density jump at rest.
    Same data, PC reconstruction: ``max |u - u0| >= NEGATIVE_CONTROL_FACTOR x`` the round-off tolerance of the
    exact test. No reference key.
    """
    defect, scale, n_ops = _contact_defect(flux, "pc")
    tol = roundoff_atol(n_ops, scale, DTYPE)
    assert defect >= NEGATIVE_CONTROL_FACTOR * tol, f"{flux}: contact defect {defect:.3e} below 1000 x {tol:.3e}"


def _expansion_shock_primitive() -> tuple[np.ndarray, np.ndarray]:
    """Return primitive ``(left, right)``: subsonic post-shock state ``| rho = 1, p = 1, v = 2 sqrt(gamma)`` (M = 2).

    Normal-shock relations: ``rho_2 = rho_1 (gamma + 1) M^2/((gamma - 1) M^2 + 2)``,
    ``p_2 = p_1 (1 + 2 gamma (M^2 - 1)/(gamma + 1))``, ``v_2 = v_1 rho_1/rho_2`` (mass flux continuity).
    """
    rho1, p1 = 1.0, 1.0
    v1 = MACH * math.sqrt(GAMMA * p1 / rho1)
    rho2 = rho1 * (GAMMA + 1.0) * MACH**2 / ((GAMMA - 1.0) * MACH**2 + 2.0)
    p2 = p1 * (1.0 + 2.0 * GAMMA * (MACH**2 - 1.0) / (GAMMA + 1.0))
    v2 = v1 * rho1 / rho2
    return np.array([rho2, v2, p2]), np.array([rho1, v1, p1])


def _expansion_shock_run(flux: str, n: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(u0, u(t_end), n_ops)``: PC, ``Extrapolate``, jump at ``x = 1/2``, ``dt`` per section 2.2 at cfl 0.5."""
    left, right = _expansion_shock_primitive()
    x = _centers(n, (0.0, 1.0))
    w = jnp.where((x < 0.5)[:, None], jnp.asarray(left), jnp.asarray(right))
    u0 = EULER.from_primitive(w)
    model = _model(EULER, PiecewiseConstant(), FLUXES[flux], n, (0.0, 1.0))
    dt0 = SHOCK_CFL * model.scheme.h / float(model.scheme.max_wave_speed(u0))
    n_steps = math.ceil(SHOCK_T_END / dt0)
    u = _run(model, u0, SHOCK_T_END / n_steps, n_steps)
    assert np.all(np.isfinite(u)), f"{flux}, n={n}: non-finite state"
    return np.asarray(u0), u, n_steps * model.ops_per_step()


def test_roe_without_fix_keeps_expansion_shock() -> None:
    """Roe (1981) without entropy fix keeps a stationary expansion shock (Harten 1983: entropy violation).

    Law: the jump satisfies Rankine-Hugoniot with speed 0, so it is a Roe eigenvector with ``lam~_1 = 0`` and the
    Roe flux equals ``f_L = f_R`` there. ``Roe("none")``, PC, ``n = 400``, ``t_end = 0.1``, ``cfl = 0.5``:
    ``assert_roundoff(max |u - u0|, scale = max |u0|, n_ops = n_steps x ops_per_step)``. No reference key.
    """
    left, right = _expansion_shock_primitive()
    assert_roundoff(
        float(
            np.max(
                np.abs(
                    np.asarray(EULER.flux(EULER.from_primitive(jnp.asarray(left))))
                    - np.asarray(EULER.flux(EULER.from_primitive(jnp.asarray(right))))
                )
            )
        ),
        scale=float(np.max(np.abs(np.asarray(EULER.flux(EULER.from_primitive(jnp.asarray(right))))))),
        n_ops=20,
        dtype=DTYPE,
        label="normal-shock relations: Rankine-Hugoniot with speed 0",
    )
    u0, u, n_ops = _expansion_shock_run("roe", SHOCK_N_NOFIX)
    assert_roundoff(
        float(np.max(np.abs(u - u0))),
        scale=float(np.max(np.abs(u0))),
        n_ops=n_ops,
        dtype=DTYPE,
        label="roe without fix: expansion shock kept",
    )


def _largest_jump_left_of_contact(n: int) -> float:
    """Largest ``|rho_{i+1} - rho_i|`` with both centers left of ``1/2 + u_* t/2`` after the Harten-fixed Roe run."""
    left, right = _expansion_shock_primitive()
    star = exact_star_state(jnp.asarray(left), jnp.asarray(right), GAMMA, n_iter=N_ITER, rtol=RTOL)
    x_cut = 0.5 + float(star.u) * SHOCK_T_END / 2.0
    _, u, _ = _expansion_shock_run("roe_harten", n)
    x = np.asarray(_centers(n, (0.0, 1.0)))
    keep = x[1:] < x_cut
    return float(np.max(np.abs(np.diff(u[:, 0]))[keep]))


@pytest.mark.slow  # measured 8.6 s and 10.9 s (four levels up to N = 1600, about 1100 steps at the finest)
def test_harten_fix_removes_expansion_shock_euler() -> None:
    """Harten (1983) entropy fix opens the Euler expansion shock into a rarefaction: the jump decays like ``h``.

    Law: with ``|lam|_fix = (lam^2 + delta^2)/(2 delta)`` for ``|lam| < delta = 0.5`` on the genuinely nonlinear
    fields the scheme converges to the entropy solution, whose left wave is a rarefaction; the largest neighbour
    density jump left of ``1/2 + u_* t/2`` (``u_*`` from ``exact_star_state``) is ``O(h)``:
    ``assert_convergence_order(expected = 1, reference_abs = 1.667, n_ops_hint = 1)`` over N = 200 .. 1600.
    No reference key.
    """
    jumps = [_largest_jump_left_of_contact(n) for n in SHOCK_LEVELS]
    hs = [1.0 / n for n in SHOCK_LEVELS]
    assert_convergence_order(
        hs, jumps, expected=1.0, reference_abs=SHOCK_JUMP, n_ops_hint=1, label="roe harten euler expansion jump"
    )


def _burgers_run(flux: str, n: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(u0, u(0.5), n_ops)`` for Burgers ``-1 | 1`` on ``[-1, 1]``, PC, ``Extrapolate``, ``dt = 0.5 h``."""
    span = (-1.0, 1.0)
    u0 = jnp.where(_centers(n, span) < 0.0, -1.0, 1.0)[:, None]
    model = _model(Burgers(), PiecewiseConstant(), FLUXES[flux], n, span)
    dt0 = BURGERS_CFL * model.scheme.h
    n_steps = math.ceil(BURGERS_T_END / dt0)
    u = _run(model, u0, BURGERS_T_END / n_steps, n_steps)
    assert np.all(np.isfinite(u)), f"{flux}, n={n}: non-finite state"
    return np.asarray(u0), u, n_steps * model.ops_per_step()


def test_harten_fix_removes_expansion_shock_burgers() -> None:
    """Burgers transonic rarefaction ``-1 | 1``: Roe keeps the expansion shock, the Harten (1983) fix removes it.

    Law: the Murman-Roe speed ``(u_L + u_R)/2 = 0`` gives zero dissipation at the jump, so ``Roe("none")`` keeps
    the jump 2 (``assert_roundoff(max |u - u0|, scale = max |u0|, n_ops = n_steps x ops_per_step)`` at
    N = 400); with ``Roe("harten", 0.5)`` the largest neighbour jump is ``O(h)``:
    ``assert_convergence_order(expected = 1, reference_abs = 2, n_ops_hint = 1)`` over N = 400 .. 3200,
    ``t_end = 0.5``, ``dt = 0.5 h``. No reference key.
    """
    u0, u, n_ops = _burgers_run("roe", BURGERS_LEVELS[0])
    assert_roundoff(
        float(np.max(np.abs(u - u0))),
        scale=float(np.max(np.abs(u0))),
        n_ops=n_ops,
        dtype=DTYPE,
        label="roe without fix: burgers expansion shock kept",
    )
    jumps = [float(np.max(np.abs(np.diff(_burgers_run("roe_harten", n)[1][:, 0])))) for n in BURGERS_LEVELS]
    hs = [2.0 / n for n in BURGERS_LEVELS]
    assert_convergence_order(
        hs, jumps, expected=1.0, reference_abs=BURGERS_JUMP, n_ops_hint=1, label="roe harten burgers expansion jump"
    )


def test_fix_does_not_touch_contact_field() -> None:
    """The Harten (1983) fix acts on genuinely nonlinear fields only: a pure contact pair keeps the Roe flux.

    Law: for equal ``v = 0`` and ``p`` (``rho = 1 | 0.1``) only the linearly degenerate field has a small speed
    (``lam~_2 = 0``) and the acoustic speeds exceed ``delta = 0.5``, so ``Roe("harten", 0.5)`` returns the
    ``Roe("none")`` flux bitwise. No reference key.
    """
    ul = EULER.from_primitive(jnp.array([1.0, 0.0, 1.0]))
    ur = EULER.from_primitive(jnp.array([0.1, 0.0, 1.0]))
    fixed = np.asarray(FLUXES["roe_harten"](EULER, ul, ur))
    plain = np.asarray(FLUXES["roe"](EULER, ul, ur))
    assert np.array_equal(fixed, plain), f"harten {fixed!r} != none {plain!r}"

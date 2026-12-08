"""P09-C11 unresolved CFD-DEM validation: Stokes settling, Ergun pressure drop, Richardson-Zaki hindered settling.

Configurations are homogeneous: ``N_CELL^3`` periodic MAC cells of side ``h`` with the spheres on a lattice of
spacing ``h / 2`` (8 per cell), so the Peskin4 deposit is uniform at every offset (each of the two cosets per axis
is a partition of unity) and every field stays uniform. The sphere diameter is fixed (``d = 0.06``) and the cell
side is sized to the target void fraction, ``h^3 = 8 V_p / (1 - eps)``. Contract: docs/design/phase-09.md section 8
(P09-C11) and docs/decisions/phase09-contract-amendments.md (amendment 11).

- ``test_stokes_settling`` (derived, no key): one-way settling of a sphere in fluid at rest under the hydrostatic
  buoyancy; the exact discrete solution of symplectic Euler, the terminal velocity ``u_t = (rho_p - rho_f) g d^2 /
  (18 mu)`` (Stokes 1851) and first-order convergence to the continuous relaxation.
- ``test_ergun_pressure_drop`` (key ``ergun1952``): a frozen bed driven by the Ergun (1952) pressure gradient of the
  superficial velocity ``U`` reaches ``eps u = U`` (model A force partition, superficial against interstitial
  velocity, ``beta`` per particle against per volume).
- ``test_hindered_settling_consistency`` (key ``richardson_zaki1954``): a settling suspension with
  ``VoidageStokes(n_RZ - 2)`` settles relative to the zero-volume-flux frame at ``eps^{n_RZ} u_t`` (Richardson and
  Zaki 1954 form), a consistency test (conductor ruling OQ9).
- ``test_richardson_zaki_wen_yu_closure`` (keys ``wen_yu1966`` and ``richardson_zaki1954``; the C11 hindered-
  settling gate): the Wen-Yu (1966) low-Reynolds-number closure gives ``n_eff = a + 2``, compared with ``n_RZ``
  within the reference band.

The consistency assertions hold to round-off for any positive closure constants (the contract's prototype used
placeholder constants), so the keyed values enter only through the test's own computation of the expected law;
only ``test_richardson_zaki_wen_yu_closure`` compares two reference values with each other. The keyed hindered-
settling tests raise ``UnverifiedReference`` until their keys are VERIFIED (BLOCKERS.md, P09-C11).

Negative controls are test-local mutants of the coupled step (``_mutant_step``): the correct ``coupled_step``
followed by the exact correction that turns it into the mutant on these uniform configurations (forces evaluated
at ``x^n``, as in the step; the uniform void fraction is unchanged by a uniform shift, and a uniform fluid
correction has zero divergence, so the projection would leave it as it is). Mutants: ``superficial`` (drag on the
superficial slip ``eps J u - v``), ``model_b`` (the fluid feels the full driving force, the particle buoyancy is
``-V_p rho_f g`` only) and ``no_buoyancy`` (no ``V_p f_mean`` on the particles).

References
----------
- Stokes, G. G. (1851). On the effect of the internal friction of fluids on the motion of pendulums. Trans.
  Cambridge Philos. Soc. 9, 8-106 (no DOI).
- Ergun, S. (1952). Fluid flow through packed columns. Chem. Eng. Prog. 48, 89-94 (no DOI).
- Richardson, J. F. and Zaki, W. N. (1954). Sedimentation and fluidisation: Part I. Trans. Inst. Chem. Eng. 32,
  35-53; reprinted in Chem. Eng. Res. Des. 75 (1997) S82-S100. doi:10.1016/S0263-8762(97)80006-8
- Wen, C. Y. and Yu, Y. H. (1966). Mechanics of fluidization. Chem. Eng. Prog. Symp. Ser. 62, 100-111 (no DOI).
- Anderson, T. B. and Jackson, R. (1967). A fluid mechanical description of fluidized beds. Ind. Eng. Chem.
  Fundam. 6, 527-539. doi:10.1021/i160024a007
- Zhou, Z. Y., Kuang, S. B., Chu, K. W. and Yu, A. B. (2010). Discrete particle simulation of particle-fluid flow:
  model formulations and their applicability. J. Fluid Mech. 661, 482-510. doi:10.1017/S002211201000306X
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.field import make_field
from cfdlab.dem.cases import sphere_state
from cfdlab.dem.cfd_dem.drag import AbstractDragLaw, ErgunWenYu, StokesDrag, VoidageStokes
from cfdlab.dem.cfd_dem.unresolved import CFDDEMState, UnresolvedCFDDEM, coupled_step, make_cfd_dem_state
from cfdlab.dem.cfd_dem.voidage import VoidFraction
from cfdlab.dem.contact import ContactModel, LinearSpringDashpot
from cfdlab.dem.models import LinearDEM
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.kernels import Peskin4
from cfdlab.ibm.transfer import LagrangianBody, interpolate, spread
from cfdlab.linalg.krylov import CG
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import (
    ToleranceError,
    assert_convergence_order,
    assert_roundoff,
    assert_within_band,
)

pytestmark = pytest.mark.validation

F64 = "float64"
RHO_P, RHO_F, MU, D, G = 2.0, 1.0, 0.05, 0.06, 9.81
V_P = math.pi * D**3 / 6.0
MASS = RHO_P * V_P
TAU_P = MASS / (3.0 * math.pi * MU * D)
U_T = -(RHO_P - RHO_F) * G * D**2 / (18.0 * MU)  # Stokes terminal velocity along z (gravity -z)
N_CELL = 2  # cells per axis; 4 lattice spheres per axis per cell pair (8 per cell)
FACES = ("face0", "face1", "face2")
STOKES_LEVELS = (10, 20, 40)  # dt = tau_p / n
STOKES_EPS = 0.9  # StokesDrag ignores eps; one-way, so the void fraction only fixes the lattice
ERGUN_EPS = (0.4, 0.6)
ERGUN_U = 0.01
ERGUN_STEPS = 3000
SETTLING_EPS = (0.5, 0.7, 0.9)
SETTLING_STEPS = 20000
CG_TOL = 1.0e-10  # pressure-solve rtol and atol (solver configuration, not an assertion tolerance)
# Inactive Wen-Yu branch of ErgunWenYu in the Ergun test (eps < eps_switch everywhere): required positive fields
# that never enter the result (the branch is selected by jnp.where); not reference values.
WY_INACTIVE = 1.0
ERGUN_SWITCH = 0.8  # above every bed eps of the Ergun test (Ergun branch)


def _cell_side(eps: float) -> float:
    """Return ``h`` with ``1 - 8 V_p / h^3 = eps`` (8 lattice spheres per cell)."""
    return (8.0 * V_P / (1.0 - eps)) ** (1.0 / 3.0)


def _model(eps: float, drag: AbstractDragLaw, *, two_way: bool, frozen: bool = False) -> UnresolvedCFDDEM:
    h = _cell_side(eps)
    n_p = (2 * N_CELL) ** 3
    grid = StaggeredGrid(shape=(N_CELL,) * 3, lower=(0.0,) * 3, upper=(N_CELL * h,) * 3, periodic=(True,) * 3, halo=1)
    contact = ContactModel(
        normal=LinearSpringDashpot(k_n=1.0, e=0.5), mu=0.5, gamma_t=0.0, mu_r=0.0, k_t_linear=0.5, walls=()
    )
    return UnresolvedCFDDEM(
        grid=grid,
        dem=LinearDEM(contact=contact, cap=n_p),
        drag=drag,
        voidage=VoidFraction(kernel=Peskin4(), eps_min=0.05),
        rho_f=RHO_F,
        mu=MU,
        solver=CG(rtol=CG_TOL, atol=CG_TOL, max_steps=200, throw=False),
        frozen_particles=frozen,
        two_way=two_way,
    )


def _state(m: UnresolvedCFDDEM) -> CFDDEMState:
    """Spheres on the ``h / 2`` lattice (offset 0.3 of a lattice step), at rest, in fluid at rest."""
    h = m.grid.spacing[0]
    k = np.arange(2 * N_CELL, dtype=float)
    x = np.stack(np.meshgrid(k, k, k, indexing="ij"), axis=-1).reshape(-1, 3)
    spheres = sphere_state((x + 0.3) * (h / 2.0), radius=D / 2.0, mass=MASS)
    z = jnp.zeros(m.grid.shape)
    return make_cfd_dem_state(m, spheres, (z, z, z))


def _body(s: CFDDEMState) -> LagrangianBody:
    pc = s.spheres.particles
    w = jnp.where(pc.active, 1.0, 0.0).astype(pc.positions.dtype)
    return LagrangianBody(markers=pc, weights=w, velocity=pc.velocities)


def _interp_u(m: UnresolvedCFDDEM, s: CFDDEMState) -> Any:
    """``J u`` at the particles, one column per face set, and ``J eps`` (cell centres)."""
    body = _body(s)
    k = m.voidage.kernel
    ju = jnp.stack(
        [interpolate(make_field(s.u[d][..., None], m.grid, loc, ("u",)), body, k) for d, loc in enumerate(FACES)],
        axis=-1,
    )
    return ju, interpolate(make_field(s.eps_cells[..., None], m.grid, "cell", ("e",)), body, k)


def _mutant_step(m: UnresolvedCFDDEM, s: CFDDEMState, dt: float, params: dict[str, Any], mutant: str) -> Any:
    """Return ``coupled_step`` turned into ``mutant`` by its exact correction on a uniform configuration."""
    s1, _ = coupled_step(m, s, dt, params)
    if mutant == "none":
        return s1
    sp = s.spheres
    act = sp.particles.active[:, None]
    fm, g = params["f_mean"], params["g"]
    dv = jnp.zeros_like(sp.particles.velocities)
    du = [jnp.zeros_like(c) for c in s1.u]
    if mutant == "superficial":
        ju, eps_p = _interp_u(m, s)
        d = 2.0 * sp.radius
        slip = ju - sp.particles.velocities
        sup = eps_p[:, None] * ju - sp.particles.velocities
        df = jnp.where(
            act, m.drag.beta(sup, eps_p, d)[:, None] * sup - m.drag.beta(slip, eps_p, d)[:, None] * slip, 0.0
        )
        dv = dt * df / sp.mass[:, None]
        if m.two_way:
            body = _body(s)
            for k, loc in enumerate(FACES):
                sf = spread(df[:, k], body, m.voidage.kernel, m.grid, loc).data[..., 0]
                du[k] = -(dt / RHO_F) * sf / s1.eps_faces[k]
    elif mutant == "model_b":
        for k in range(3):
            du[k] = (dt / RHO_F) * (1.0 - s.eps_faces[k]) * fm[k] / s1.eps_faces[k]
        dv = jnp.where(act, dt * sp.particles.volumes[:, None] * (-RHO_F * g - fm) / sp.mass[:, None], 0.0)
    elif mutant == "no_buoyancy":
        dv = jnp.where(act, -dt * sp.particles.volumes[:, None] * fm / sp.mass[:, None], 0.0)
    else:
        raise ValueError(f"unknown mutant {mutant}")
    u1 = tuple(c + e for c, e in zip(s1.u, du, strict=True))
    if m.frozen_particles:
        return eqx.tree_at(lambda q: q.u, s1, u1)
    pc = s1.spheres.particles
    return eqx.tree_at(
        lambda q: (q.u, q.spheres.particles.velocities, q.spheres.particles.positions),
        s1,
        (u1, pc.velocities + dv, pc.positions + dt * dv),
    )


@eqx.filter_jit
def _run(m: UnresolvedCFDDEM, s: CFDDEMState, dt: float, n_steps: int, params: dict[str, Any], mutant: str) -> Any:
    """Integrate ``n_steps`` steps; return the final state and the z velocity of every particle after each step."""

    def body(q: CFDDEMState, _: Any) -> Any:
        q1 = _mutant_step(m, q, dt, params, mutant)
        return q1, q1.spheres.particles.velocities[:, 2]

    return jax.lax.scan(body, s, None, length=n_steps)


def _params(g_z: float, f_z: float, f_x: float = 0.0) -> dict[str, Any]:
    return {"g": jnp.asarray([0.0, 0.0, g_z]), "f_mean": jnp.asarray([f_x, 0.0, f_z])}


# --------------------------------------------------------------------------------------------
# Stokes settling (derived, no key)
# --------------------------------------------------------------------------------------------


def _stokes_run(n: int, mutant: str = "none") -> tuple[Any, Any, float, int]:
    """One-way settling for ``60 tau_p`` at ``dt = tau_p / n``: (final state, z-velocity history, dt, steps)."""
    m = _model(STOKES_EPS, StokesDrag(mu=MU), two_way=False)
    dt = TAU_P / n
    n_steps = 60 * n
    s, vz = _run(m, _state(m), dt, n_steps, _params(-G, RHO_F * G), mutant)
    return s, np.asarray(vz), dt, n_steps


@pytest.mark.slow  # 41.2 s loaded (4 runs, 4800 coupled steps)
def test_stokes_settling(record_property):
    """Stokes (1851) settling of a sphere under hydrostatic buoyancy, one-way coupling, fluid at rest.

    With ``f_mean = -rho_f g`` the fluid stays at rest and the particle obeys ``v_{k+1} = v_k + (dt / tau_p) (u_t -
    v_k)``, ``tau_p = m / (3 pi mu d)``, ``u_t = (rho_p - rho_f) g d^2 / (18 mu)`` (derived): (a) the discrete
    solution ``v_k = u_t (1 - (1 - dt / tau_p)^k)`` holds to round-off; (b) after ``60 tau_p`` ``v = u_t`` to
    round-off; (c) the error against ``u_t (1 - exp(-t / tau_p))`` converges at order 1 in ``dt``. Negative control:
    without the particle buoyancy ``V_p f_mean`` the settling velocity is ``u_t rho_p / (rho_p - rho_f) = 2 u_t``.
    """
    errs = []
    for n in STOKES_LEVELS:
        _, vz, dt, n_steps = _stokes_run(n)
        k = np.arange(1, n_steps + 1, dtype=float)[:, None]
        discrete = U_T * (1.0 - (1.0 - dt / TAU_P) ** k)
        defect = float(np.max(np.abs(vz - discrete)))
        record_property(f"discrete_defect_n{n}", defect)
        assert_roundoff(defect, scale=abs(U_T), n_ops=10 * n_steps, dtype=F64, label=f"stokes_discrete_n{n}")
        final = float(np.max(np.abs(vz[-1] - U_T)))
        record_property(f"terminal_rel_n{n}", final / abs(U_T))
        assert_roundoff(final, scale=abs(U_T), n_ops=10 * n_steps, dtype=F64, label=f"stokes_terminal_n{n}")
        errs.append(float(np.max(np.abs(vz - U_T * (1.0 - np.exp(-k * dt / TAU_P))))))
    record_property("continuous_errors", errs)
    assert_convergence_order(
        [1.0 / n for n in STOKES_LEVELS], errs, expected=1.0, reference_abs=abs(U_T), label="stokes_relaxation_order"
    )
    _, vz, _, n_steps = _stokes_run(STOKES_LEVELS[0], "no_buoyancy")
    record_property("no_buoyancy_ratio", float(vz[-1, 0]) / U_T)
    with pytest.raises(ToleranceError):
        assert_roundoff(
            float(np.max(np.abs(vz[-1] - U_T))),
            scale=abs(U_T),
            n_ops=10 * n_steps,
            dtype=F64,
            label="stokes_terminal_no_buoyancy",
        )


# --------------------------------------------------------------------------------------------
# Ergun pressure drop (key ergun1952)
# --------------------------------------------------------------------------------------------


def _ergun_run(eps: float, k1: float, k2: float, mutant: str) -> tuple[float, float]:
    """Frozen bed driven by the Ergun gradient of ``U``: return ``max |eps u_x - U|`` and the mean ``eps u_x``."""
    law = ErgunWenYu(
        mu=MU, rho_f=RHO_F, k1=k1, k2=k2, n_wy=WY_INACTIVE, c1=WY_INACTIVE, c2=WY_INACTIVE, eps_switch=ERGUN_SWITCH
    )
    m = _model(eps, law, two_way=True, frozen=True)
    s0 = _state(m)
    eps_c = np.asarray(s0.eps_cells)
    gradient = k1 * MU * (1.0 - eps) ** 2 * ERGUN_U / (eps**3 * D**2) + k2 * RHO_F * (1.0 - eps) * ERGUN_U**2 / (
        eps**3 * D
    )
    beta_vol = (1.0 - eps) * (k1 * (1.0 - eps) * MU / (eps * D**2) + k2 * RHO_F * ERGUN_U / (eps * D))
    dt = 0.2 * eps * RHO_F / beta_vol
    s, _ = _run(m, s0, dt, ERGUN_STEPS, _params(0.0, 0.0, gradient), mutant)
    eu = np.asarray(s.eps_faces[0]) * np.asarray(s.u[0])
    assert_roundoff(float(np.ptp(eps_c)), scale=1.0, n_ops=64 * m.dem.cap, dtype=F64, label=f"ergun_uniform_eps{eps}")
    return float(np.max(np.abs(eu - ERGUN_U))), float(np.mean(eu))


@pytest.mark.slow  # 33.8 s loaded (6 runs of 3000 coupled steps)
def test_ergun_pressure_drop(record_property):
    """Ergun (1952) pressure drop of a fixed bed: the Ergun gradient of ``U`` drives the superficial velocity ``U``.

    Frozen bed, ``ErgunWenYu`` on its Ergun branch with ``k1``, ``k2`` from ``ergun1952``, ``f_mean`` equal to
    ``k1 mu (1 - eps)^2 U / (eps^3 d^2) + k2 rho_f (1 - eps) U^2 / (eps^3 d)``; at steady state (3000 steps of
    ``dt = 0.2 eps rho_f / beta_vol``) ``eps u = U`` to round-off, for any positive constants (model A partition:
    the fluid feels ``eps f_mean``, the drag acts on the interstitial slip, ``beta`` per particle times ``(1 - eps)
    / V_p`` per volume). Negative controls: superficial slip and the model B partition miss by ``O(1)``.
    """
    k1 = reference("ergun1952.viscous").value
    k2 = reference("ergun1952.inertial").value
    assert isinstance(k1, float)
    assert isinstance(k2, float)
    n_ops = ERGUN_STEPS * _model(0.5, StokesDrag(mu=MU), two_way=True, frozen=True).ops_per_step()
    for eps in ERGUN_EPS:
        defect, mean = _ergun_run(eps, k1, k2, "none")
        record_property(f"ergun_rel_eps{eps}", defect / ERGUN_U)
        assert_roundoff(defect, scale=ERGUN_U, n_ops=n_ops, dtype=F64, label=f"ergun_eps{eps}")
        assert mean > 0.0
        for mutant in ("superficial", "model_b"):
            bad, bad_mean = _ergun_run(eps, k1, k2, mutant)
            record_property(f"ergun_{mutant}_rel_eps{eps}", bad_mean / ERGUN_U - 1.0)
            with pytest.raises(ToleranceError):
                assert_roundoff(bad, scale=ERGUN_U, n_ops=n_ops, dtype=F64, label=f"ergun_{mutant}_eps{eps}")


# --------------------------------------------------------------------------------------------
# hindered settling (keys richardson_zaki1954 and wen_yu1966)
# --------------------------------------------------------------------------------------------


def _settling_run(eps: float, n_v: float, mutant: str = "none") -> dict[str, Any]:
    """Two-way uniform suspension under ``f_mean = -rho_mix g`` with ``VoidageStokes(n_v)`` to steady state.

    Returns ``(v - j) / u_t`` (``j = eps u + (1 - eps) v``, z components), the momentum drift and its scale.
    """
    m = _model(eps, VoidageStokes(mu=MU, n=n_v), two_way=True)
    s0 = _state(m)
    rho_mix = eps * RHO_F + (1.0 - eps) * RHO_P
    params = _params(-G, rho_mix * G)
    beta = 3.0 * math.pi * MU * D * eps ** (-n_v)
    number = 8.0 / m.grid.spacing[0] ** 3
    dt = 0.2 * min(MASS / beta, eps * RHO_F / (number * beta))
    s, _ = _run(m, s0, dt, SETTLING_STEPS, params, mutant)
    eps_m = float(np.mean(np.asarray(s.eps_cells)))
    u = float(np.mean(np.asarray(s.u[2])))
    v = float(np.mean(np.asarray(s.spheres.particles.velocities)[:, 2]))
    j = eps_m * u + (1.0 - eps_m) * v
    h3 = math.prod(m.grid.spacing)
    drift = float(np.max(np.abs(np.asarray(m.momentum(s)) - np.asarray(m.momentum(s0)))))
    eps_sum = float(np.sum(np.asarray(s.eps_faces[2]))) * h3
    n_p = m.dem.cap
    body = SETTLING_STEPS * dt * G * (RHO_F * eps_sum + n_p * MASS + rho_mix * (eps_sum + n_p * V_P))
    mom = RHO_F * float(np.sum(np.abs(np.asarray(s.eps_faces[2]) * np.asarray(s.u[2])))) * h3 + n_p * MASS * abs(v)
    return {
        "ratio": (v - j) / U_T,
        "drift": drift,
        "scale": body + mom,
        "n_ops": SETTLING_STEPS * m.ops_per_step(),
    }


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow  # 3 x 20000 coupled steps plus 9 mutant runs (contract P09-C11)
def test_hindered_settling_consistency(record_property):
    """Richardson-Zaki (1954) form from model A: ``(v - j) / u_t = eps^{n_RZ}`` with ``VoidageStokes(n_RZ - 2)``.

    Consistency test, not the gate value (conductor ruling OQ9). Derived for a uniform suspension under model A:
    the slip is ``eps^{n_v + 1} u_t`` and the settling velocity relative to the zero-volume-flux frame is
    ``eps^{n_v + 2} u_t``, for any positive ``n_v``; total momentum is conserved (``f_mean = -rho_mix g``).
    Negative controls (superficial slip, model B, no particle buoyancy) miss by ``O(1e-2)`` or more.
    """
    n_rz = reference("richardson_zaki1954.n_low_re").value
    assert isinstance(n_rz, float)
    n_v = n_rz - 2.0
    for eps in SETTLING_EPS:
        r = _settling_run(eps, n_v)
        defect = abs(r["ratio"] - eps**n_rz)
        record_property(f"hindered_defect_eps{eps}", defect)
        assert_roundoff(defect, scale=1.0, n_ops=r["n_ops"], dtype=F64, label=f"hindered_eps{eps}")
        record_property(f"hindered_momentum_eps{eps}", r["drift"])
        assert_roundoff(r["drift"], scale=r["scale"], n_ops=r["n_ops"], dtype=F64, label=f"hindered_mom_eps{eps}")
        for mutant in ("superficial", "model_b", "no_buoyancy"):
            bad = _settling_run(eps, n_v, mutant)
            record_property(f"hindered_{mutant}_eps{eps}", bad["ratio"])
            with pytest.raises(ToleranceError):
                assert_roundoff(
                    abs(bad["ratio"] - eps**n_rz),
                    scale=1.0,
                    n_ops=bad["n_ops"],
                    dtype=F64,
                    label=f"hindered_{mutant}_eps{eps}",
                )


def _wen_yu_model_a_exponent(printed: float) -> float:
    """Derive the exponent ``a`` of model A's per-particle Stokes-limit coefficient ``3 pi mu d eps^(-a)``.

    Amendment 11 (a): the exponent is derived from the quoted form, not passed straight into ``VoidageStokes``.
    ``printed`` is the exponent of ``eps`` as the source prints it in the Wen-Yu drag on a particle in a suspension
    (the form the ``wen_yu1966.voidage_exponent`` leaf records and ``ErgunWenYu`` implements): per unit volume
    ``beta_vol = (3/4) C_D eps (1 - eps) rho_f |s| eps^(printed) / d`` with ``C_D = 24 / Re`` (low Reynolds number)
    and ``Re = eps rho_f |s| d / mu``. Model A's per-particle coefficient is ``beta_vol V_p / (1 - eps)``. The test
    evaluates that chain at two void fractions and returns ``a = -d ln beta / d ln eps`` (exact here: a power law).
    If the auditor's quote is in another form (for example on the pressure gradient, or model B), this mapping must
    be re-derived from the quote before the comparison runs (reported, contract section 8).
    """

    def beta(eps: float) -> float:
        slip = 1.0  # cancels in the Stokes limit
        re = eps * RHO_F * slip * D / MU
        c_d = 24.0 / re
        beta_vol = 0.75 * c_d * eps * (1.0 - eps) * RHO_F * slip * eps**printed / D
        return beta_vol * V_P / (1.0 - eps)

    e1, e2 = 0.5, 0.9
    return -(math.log(beta(e2)) - math.log(beta(e1))) / (math.log(e2) - math.log(e1))


@pytest.mark.reference_blocked  # reads an UNVERIFIED reference key (BLOCKERS.md)
@pytest.mark.slow  # 3 x 20000 coupled steps plus 9 mutant runs (contract P09-C11)
def test_richardson_zaki_wen_yu_closure(record_property):
    """C11 hindered-settling gate: the Wen-Yu (1966) closure reproduces the Richardson-Zaki (1954) exponent.

    Uniform suspension with ``VoidageStokes(a)``, ``a`` derived from the ``wen_yu1966`` exponent
    (``_wen_yu_model_a_exponent``), ``eps`` in ``{0.5, 0.7, 0.9}``, particle Reynolds number
    ``rho_f |u_t| d / mu = 0.047``. Derived (model A): ``n_eff = a + 2`` at every ``eps``, asserted to round-off in
    ``(v - j) / u_t``; then ``n_eff`` against ``n_RZ`` within the band of ``richardson_zaki1954.n_low_re``. The
    mutant shifts of ``n_eff`` (superficial slip, no buoyancy, model B) are recorded, not asserted (contract: which
    mutants fall outside the band depends on the band; reported when the keys are VERIFIED).
    """
    ref_rz = reference("richardson_zaki1954.n_low_re")
    ref_wy = reference("wen_yu1966.voidage_exponent")
    assert isinstance(ref_rz.value, float)
    assert isinstance(ref_wy.value, float)
    record_property("wen_yu_locator", ref_wy.locator)
    record_property("wen_yu_quote", ref_wy.quote)
    a = _wen_yu_model_a_exponent(ref_wy.value)
    record_property("wen_yu_a", a)
    for eps in SETTLING_EPS:
        r = _settling_run(eps, a)
        assert_roundoff(abs(r["ratio"] - eps ** (a + 2.0)), scale=1.0, n_ops=r["n_ops"], dtype=F64, label=f"wy_{eps}")
        n_eff = math.log(r["ratio"]) / math.log(eps)
        record_property(f"n_eff_eps{eps}", n_eff)
        for mutant in ("superficial", "no_buoyancy", "model_b"):
            bad = _settling_run(eps, a, mutant)
            record_property(f"n_eff_shift_{mutant}_eps{eps}", math.log(bad["ratio"]) / math.log(eps) - n_eff)
        assert_within_band(
            n_eff, ref=ref_rz.value, band=ref_rz.band, label=f"wen_yu_n_eff_eps{eps}", band_kind=ref_rz.band_kind
        )

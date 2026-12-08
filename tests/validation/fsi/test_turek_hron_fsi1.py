"""Turek-Hron FSI1: steady flow around the elastic flag at Re 20 (criterion P7F-C08).

Benchmark checked: Turek and Hron (2006, doi:10.1007/3-540-34596-5_15), FSI1: tip displacement ``(u_x, u_y)`` at A
and drag and lift of cylinder plus flag, against the VERIFIED leaves ``turek_hron2006_fsi1.{ux,uy,drag,lift}``
(rule 2, ``band_kind`` proposed, docs/decisions/references.md "Phase 7F step P"); every setup number comes from
``turek_hron2006_fsi1.params``. Contract docs/design/phase-7F.md revision 2, section 8 P7F-C08.

Steady coupled fixed point on the wet-node displacement ``x`` (Dirichlet-Neumann, Degroote et al. 2009 IQN-ILS,
doi:10.1016/j.compstruc.2008.11.013): ``x -> markers(x)`` (``flag_kinematics``) ``->`` steady option b IBM fluid
(pseudo-time from the ``x = 0`` steady state, every solve to the relative steady residual
``max |u^{n+1} - u^n| / (dt U^2 / D) <= FSI1_STEADY_TOL = 1e-10``) ``->`` nodal load ``W^T ell`` with
``ell_k = -rho_f F_k dV_k`` (steady: no inner-fluid term) ``->`` SVK ``static_solve`` (Q2 ``40 x 4``, no gravity)
``-> x``; ``solve_interface`` with ``IQNILS(history = n_if)``, coupling relative tolerance ``1e-8`` (solver
setting). Fluid ``D / h = 32``, the ``D / h = 16`` result printed (measured gap, never added to a band): the spike
S-TH fallback of section 9 (the CFD1 ``D / h = 40`` estimate of 4.98 h exceeded the 4 h budget).
Modeling gaps (the first-order diffuse interface of the IBM fluid) are reported as measured quantities. A miss with
VERIFIED keys is the pre-registered kind-other block of section 16 H2.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.bc.ghost import ConvectiveOutflow, Inflow, NoSlip
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.coupling import IQNILS, solve_interface
from cfdlab.fsi.ibm_fluid import SurfaceKinematics
from cfdlab.fsi.svk import SaintVenantKirchhoff2D
from cfdlab.fsi.turek_hron import TurekHronGeometry, drag_lift, flag_boundary, flag_kinematics, flag_mesh
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3, assemble_forcing_matrix
from cfdlab.ibm.kernels import Peskin4
from cfdlab.incompressible.mac_model import MACNavierStokes
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.provenance import reference
from cfdlab.testing.tolerances import assert_within_band

# Withdrawn from the 7F gate as a CPU-resolution limitation (human ruling 2026-12-05); kept, marked, bands unchanged.
pytestmark = [pytest.mark.validation, pytest.mark.slow, pytest.mark.known_shortfall]

FLUID_LEVELS = (16, 32)  # D / h: S-TH fallback (section 9; D / h = 40 estimate 4.98 h > 4 h); the gate compares 32
SVK_LEVEL = (40, 4)
FSI1_STEADY_TOL = 1.0e-10  # relative steady residual of every fluid solve (contract: 100 x below the coupling rtol)
COUPLING_RTOL = 1.0e-8  # contract C08
COUPLING_ATOL = 1.0e-14  # per unit interface scale (fsi.coupling COUPLING_ATOL convention)
COUPLING_MAX_ITER = 30
OMEGA0 = 0.5  # first relaxed IQN-ILS step
MAX_T = 2000.0  # pseudo-time cap of each fluid solve
CHUNK = 200
NEWTON_RTOL, NEWTON_ATOL, NEWTON_STEPS = 1.0e-12, 1.0e-16, 40
CG_RTOL, CG_ATOL, CG_MAX_STEPS = 1.0e-12, 1.0e-10, 20000


def _row():
    return np.atleast_2d(np.asarray(reference("turek_hron2006_fsi1.params").value))[0]


class _Parabola(eqx.Module):
    """Turek-Hron inflow ``u = 1.5 U y (H - y) / (H / 2)^2``, ``v = 0``."""

    u_mean: float = eqx.field(static=True)
    height: float = eqx.field(static=True)

    def __call__(self, x, t, params):
        """Return the inflow velocity at the face points ``x``."""
        y = x[..., 1]
        u = 6.0 * self.u_mean * y * (self.height - y) / self.height**2
        return jnp.stack([u, jnp.zeros_like(u)], axis=-1)


class FluxCorrectedBC(StaggeredVelocityBC):
    """Orlanski outflow tendency minus its face mean (P05-C08): the outflow flux keeps the inflow flux."""

    def outflow_tendency(self, u, grid, t, params):
        """Return the Orlanski tendency with the mean of the outflow-face column removed."""
        r = StaggeredVelocityBC.outflow_tendency(self, u, grid, t, params)
        col = r[0][-1, :]
        return (r[0].at[-1, :].set(col - jnp.mean(col)), *r[1:])


def _structure(row, geom):
    rho_s, nu_s, mu_s = (float(row[i]) for i in (0, 1, 2))
    space = FunctionSpace(flag_mesh(geom, *SVK_LEVEL), 2, components=2)
    clamped, wet = flag_boundary(space, geom)
    newton = NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=NEWTON_STEPS,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=False,
    )
    lam = 2.0 * mu_s * nu_s / (1.0 - 2.0 * nu_s)
    return SaintVenantKirchhoff2D(
        space=space, rho_s=rho_s, lame_mu=mu_s, lame_lambda=lam, clamped_dofs=clamped, wet_nodes=wet, newton=newton
    )


class _Case(eqx.Module):
    """FSI1 fluid at one ``D / h``: model, option b stepper, flag kinematics and the step settings."""

    model: MACNavierStokes
    stepper: DirectForcingSSPRK3
    kin: SurfaceKinematics
    dt: float
    nu: float
    rho_f: float
    u_mean: float
    diameter: float

    def fluid_at(self, x, s0):
        """Return the steady option b fluid around the flag displaced by ``x``, run from ``s0``.

        Assembled J P S of the fixed markers; returns the state, the step force per marker, the marker set and the
        final relative residual.
        """
        body = self.kin.markers(x, x, self.dt)
        plain = eqx.tree_at(lambda st: st.body, self.stepper, body)
        mat = assemble_forcing_matrix(plain, self.model)
        st = eqx.tree_at(lambda s: s.forcing_matrix, plain, mat, is_leaf=lambda a: a is None)
        params = {"nu": self.nu}
        scale = self.dt * self.u_mean**2 / self.diameter

        def chunk(c):
            s, _, n = c
            s = jax.lax.fori_loop(0, CHUNK - 1, lambda i, s: st.step(self.model, s, None, 0.0, self.dt, params)[0], s)
            s1 = st.step(self.model, s, None, 0.0, self.dt, params)[0]
            res = jnp.maximum(jnp.max(jnp.abs(s1[0] - s[0])), jnp.max(jnp.abs(s1[1] - s[1]))) / scale
            return s1, res, n + CHUNK

        def going(c):
            _, res, n = c
            return (res > FSI1_STEADY_TOL) & (n * self.dt < MAX_T) & jnp.isfinite(res)

        s, res, _ = jax.lax.while_loop(going, chunk, (s0, jnp.asarray(jnp.finfo(s0[0].dtype).max, s0[0].dtype), 0))
        force = st.marker_force(self.model, s, 0.0, self.dt, params)
        return s, force, body, res

    def load(self, force, body):
        """Nodal flag load ``W^T ell``, ``ell_k = -rho_f F_k dV_k`` (steady: no inner-fluid term)."""
        ell = -self.rho_f * body.weights[:, None] * force
        return self.kin.interface_load(ell)


def _fluid_case(row, geom, dh, wet_positions):
    rho_f, nu, u_mean = (float(row[i]) for i in (3, 4, 5))
    h = geom.diameter / dh
    g = StaggeredGrid(
        shape=(round(geom.length / h), round(geom.height / h)),
        lower=(0.0, 0.0),
        upper=(geom.length, geom.height),
        periodic=(False, False),
        halo=1,
    )
    wall = NoSlip((0.0, 0.0))
    inflow = _Parabola(u_mean=u_mean, height=geom.height)
    bc = FluxCorrectedBC(rules=((Inflow(inflow), ConvectiveOutflow(1.5 * u_mean)), (wall, wall)), order=2)
    pb = poisson_problem_for(g)
    model = MACNavierStokes(
        grid=g,
        bc=bc,
        projection=MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb)),
        forcing=(),
        form="skew",
    )
    kin = flag_kinematics(geom, h, wet_positions)
    cg = CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=CG_MAX_STEPS)
    stepper = DirectForcingSSPRK3(body=kin.body, kernel=Peskin4(), n_forcing_iterations=1, force_solver=cg)
    dt = min(0.35 * h / (1.5 * 1.5 * u_mean), 0.2 * h * h / nu)
    case = _Case(
        model=model, stepper=stepper, kin=kin, dt=dt, nu=nu, rho_f=rho_f, u_mean=u_mean, diameter=geom.diameter
    )
    u0 = inflow(g.coordinates("face0"), 0.0, None)[..., 0]
    return case, (u0, jnp.zeros((g.shape[0], g.shape[1] + 1)))


def _fsi1(dh):
    """Steady FSI1 at fluid ``D / h = dh``: tip (u_x, u_y) at A, (drag, lift), coupling record, fluid residual."""
    row = _row()
    geom = TurekHronGeometry.from_params(row)
    svk = _structure(row, geom)
    wet_pos = svk.space.nodes[svk.wet_nodes]
    case, s_init = _fluid_case(row, geom, dh, wet_pos)
    n_if = 2 * svk.wet_nodes.shape[0]
    s_ref = eqx.filter_jit(case.fluid_at)(jnp.zeros(n_if), s_init)[0]  # x = 0 steady state: the warm start

    def interface_map(x, s0):
        _, force, body, _ = case.fluid_at(x, s0)
        u = svk.static_solve(case.load(force, body), (0.0, 0.0), None)
        return u[svk.wet_nodes].reshape(-1)

    scale = float(geom.flag_thickness)  # interface scale of the case (flag thickness)
    sol = eqx.filter_jit(
        lambda s0: solve_interface(
            interface_map,
            jnp.zeros(n_if),
            s0,
            IQNILS(omega0=OMEGA0, history=n_if),
            rtol=COUPLING_RTOL,
            atol=COUPLING_ATOL * scale,
            max_iter=COUPLING_MAX_ITER,
            adjoint_solver=DenseLU(throw=False),
        )
    )(s_ref)
    _, force, body, res = eqx.filter_jit(case.fluid_at)(sol.x, s_ref)
    u = svk.static_solve(case.load(force, body), (0.0, 0.0), None)
    tip = np.asarray(svk.tip_displacement(u, (geom.point_a_x, geom.point_a_y)))
    forces = np.asarray(drag_lift((force, body), geom, {"rho_f": case.rho_f}))
    return tip, forces, sol, float(res)


def _check(value, key, label):
    ref = reference(key)
    assert_within_band(value, ref=float(ref.value), band=float(ref.band), label=label, band_kind=ref.band_kind)


def test_fsi1_steady_tip_and_forces():
    """Turek-Hron FSI1 (Re 20, steady): tip displacement at A and drag/lift at D / h = 32 inside the bands.

    The D / h = 16 run is printed as the measured discretization gap of the IBM fluid (first-order interface).
    """
    out = {dh: _fsi1(dh) for dh in FLUID_LEVELS}
    for dh, (tip, f, sol, res) in out.items():
        print(
            f"FSI1 D/h={dh}: ux {tip[0]:.6e} uy {tip[1]:.6e} drag {f[0]:.6f} lift {f[1]:.6f} coupling it "
            f"{int(sol.n_iter)} residual {float(sol.residual_norm):.3e} converged {bool(sol.converged)} "
            f"fluid res {res:.2e}"
        )
    tip, f, sol, res = out[FLUID_LEVELS[-1]]
    gap_tip, gap_f = tip - out[FLUID_LEVELS[0]][0], f - out[FLUID_LEVELS[0]][1]
    print(f"FSI1 gap D/h 16 -> 32: tip {gap_tip.tolist()} forces {gap_f.tolist()}")
    assert bool(sol.converged)  # coupling reached rtol 1e-8
    assert res <= FSI1_STEADY_TOL  # the last fluid solve reached its steady tolerance
    for k, value in zip(("ux", "uy", "drag", "lift"), (*tip, *f), strict=True):
        _check(value, f"turek_hron2006_fsi1.{k}", f"fsi1_{k}")

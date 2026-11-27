"""Unit tests of cfdlab.ibm.direct_forcing (contract docs/design/phase-05.md sections 5.3, 4.11, 8 and 10).

Direct-forcing immersed boundary (Uhlmann 2005, doi:10.1016/j.jcp.2005.03.017) with multi-direct forcing
iterations (Luo et al. 2007, doi:10.1103/PhysRevE.76.066709) inside SSPRK3 in Shu-Osher form (Shu and Osher 1988,
doi:10.1016/0021-9991(88)90177-5) on the MAC model: an independent stage-by-stage transcription of the section 5.3
algorithm, exactness on a uniform flow that matches the body velocity, reduction to SSPRK3 when no marker is
active, the momentum balance (the step's momentum change equals ``dt`` times the spread marker force, by the
partition of unity of the kernels and momentum conservation of the skew form and the projection), slip reduction
by the forcing iterations, discrete solenoidality, boundary data on a walled box, ``ImmersedForce``, and the D4
checklist (dtype, jit, vmap, check_grads, retracing, invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import NoSlip
from cfdlab.bc.staggered import StaggeredVelocityBC
from cfdlab.core.interfaces import Field
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.ibm.direct_forcing import DirectForcingSSPRK3, ImmersedForce, assemble_forcing_matrix
from cfdlab.ibm.kernels import Peskin4, Roma3
from cfdlab.ibm.transfer import circle_body, interpolate, spread
from cfdlab.incompressible.mac_model import MACNavierStokes, make_mac
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.krylov import CG
from cfdlab.testing import fixtures as F
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

F64 = jnp.float64
NU = 0.05
PARAMS = {"nu": NU}
DT = 0.01
KERNELS = {"peskin4": Peskin4(), "roma3": Roma3()}
CG_RTOL = 0.0  # forcing-solve relative tolerance (solver configuration, not an assertion tolerance)
CG_ATOL = 1.0e-10  # forcing-solve tolerance (solver configuration, not an assertion tolerance)
CG_MAX_STEPS = 2000
STAGES = ((0.0, 1.0, 0.0), (0.75, 0.25, 1.0), (1.0 / 3.0, 2.0 / 3.0, 0.5))  # (a, b, c): Shu-Osher weights, t + c dt
STAGE_WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)  # SSPRK3 quadrature weights of the stage forces


def _model(n=8):
    return make_mac(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0))


def _body(n=8, capacity=None, dtype=F64, velocity=None):
    h = 1.0 / n
    nm = math.ceil(2.0 * math.pi * 0.15 / h)
    b = circle_body((0.5, 0.5), 0.15, h, nm if capacity is None else capacity, dtype)
    if velocity is not None:
        vel = jnp.where(b.markers.active[:, None], jnp.asarray(velocity, dtype), 0.0)
        b = eqx.tree_at(lambda x: x.velocity, b, vel.astype(dtype))
    return b


def _stepper(n_iter=1, kernel="peskin4", n=8, body=None):
    return DirectForcingSSPRK3(
        body=_body(n) if body is None else body, kernel=KERNELS[kernel], n_forcing_iterations=n_iter
    )


def _state(m, dtype=F64, boost=(1.0, 0.5)):
    """Projected shear perturbation plus a uniform velocity (periodic, solenoidal after the projection)."""
    x0 = m.grid.coordinates("face0")
    x1 = m.grid.coordinates("face1")
    u = 0.3 * jnp.sin(2.0 * math.pi * x0[..., 1]) + 0.1 * jnp.cos(2.0 * math.pi * (x0[..., 0] + x0[..., 1]))
    v = 0.2 * jnp.sin(2.0 * math.pi * x1[..., 0])
    pu = m.projection((u, v)).velocity
    return tuple((p + c).astype(dtype) for p, c in zip(pu, boost, strict=True))


def _n_solve(g):
    """Dependent chain of one transform-based solve, ``4 ceil(log2 N_cells) + 8`` (contract 2.2)."""
    return 4 * math.ceil(math.log2(math.prod(g.shape))) + 8


def _n_step(m, kernel, n_iter):
    """Dependent chain of one step: three stages of a projected tendency, the forcing passes and a projection."""
    return 3 * (m.ops_per_step() // 4 + n_iter * 2 * kernel.support**2 + _n_solve(m.grid))


def _maxabs(t):
    return max(float(jnp.max(jnp.abs(x))) for x in jax.tree.leaves(t))


def _jvel(m, u, body, kernel):
    """``J u`` per component at the markers, shape (cap, 2)."""
    cols = [
        interpolate(Field(ud[..., None], m.grid, ("face0", "face1")[d], ("u",)), body, kernel) for d, ud in enumerate(u)
    ]
    return jnp.stack(cols, axis=-1)


def _reference_step(m, s, body, kernel, n_iter, t, dt, params):
    """Transcription of section 5.3 with amendment (P05-C08 debug): passes force ``J P u~``, then projection."""
    x, forces = s, []
    for a, b, c in STAGES:
        rhs = m.explicit_rhs(x, t + c * dt, params)
        u = tuple(a * s0 + b * (xi + dt * ri) for s0, xi, ri in zip(s, x, rhs, strict=True))
        total = jnp.zeros_like(body.velocity)
        for _ in range(n_iter):
            f = (body.velocity - _jvel(m, m.projection(u).velocity, body, kernel)) / (b * dt)
            f = jnp.where(body.markers.active[:, None], f, 0.0)
            total = total + f
            u = tuple(
                ud + b * dt * spread(f[:, d], body, kernel, m.grid, ("face0", "face1")[d]).data[..., 0]
                for d, ud in enumerate(u)
            )
        forces.append(total)
        x = m.projection(u).velocity
    force = sum(w * fi for w, fi in zip(STAGE_WEIGHTS, forces, strict=True))
    return x, force


_step_jit = eqx.filter_jit(lambda st, m, s, t, dt, p: st.step(m, s, None, t, dt, p)[0])
_force_jit = eqx.filter_jit(lambda st, m, s, t, dt, p: st.marker_force(m, s, t, dt, p))
_ref_jit = eqx.filter_jit(_reference_step)


def test_declared_order():
    """Contract section 5.3: declared first order (the forcing is first order in time at the interface)."""
    assert DirectForcingSSPRK3.order == 1


@pytest.mark.slow
@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize("n_iter", [1, 3])
def test_matches_stage_transcription(kernel, n_iter):
    """Uhlmann (2005) and Luo et al. (2007): the step equals the section 5.3 transcription.

    Uhlmann (2005) direct forcing, Luo et al. (2007) iterations: step and marker force equal the section 5.3
    stage-by-stage transcription (predictor, ``F = (U_b - J P u~)/(b dt)``, ``u~ += b dt S F``, projection).
    """
    m = _model()
    s = _state(m)
    st = _stepper(n_iter, kernel)
    got = _step_jit(st, m, s, 0.0, DT, PARAMS)
    force = _force_jit(st, m, s, 0.0, DT, PARAMS)
    want, want_force = _ref_jit(m, s, st.body, st.kernel, n_iter, 0.0, DT, PARAMS)
    n_ops = _n_step(m, st.kernel, n_iter)
    for d in range(2):
        assert_array_roundoff(got[d], want[d], n_ops=n_ops, dtype=F64, label=f"df_state_{kernel}_{n_iter}_{d}")
    assert_array_roundoff(force, want_force, n_ops=n_ops, dtype=F64, label=f"df_force_{kernel}_{n_iter}")
    assert _maxabs(want_force) > 1.0  # a nontrivial force: the body sits in a moving fluid


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_uniform_flow_matching_body_is_exact(kernel):
    """Hand value: a uniform flow equal to the body velocity is a fixed point.

    Hand value: a uniform flow equal to the body velocity is a fixed point (skew convection and the viscous term
    vanish, ``J U = U`` by the partition of unity ``sum_j phi(r - j) = 1``), so ``F = 0`` and ``u`` is kept.
    """
    m = _model()
    vel = (1.0, 0.5)
    s = tuple(jnp.full(m.grid.measure(("face0", "face1")[d]).shape, vel[d], F64) for d in range(2))
    st = _stepper(3, kernel, body=_body(velocity=vel))
    got = _step_jit(st, m, s, 0.0, DT, PARAMS)
    force = _force_jit(st, m, s, 0.0, DT, PARAMS)
    n_ops = _n_step(m, st.kernel, 3)
    for d in range(2):
        assert_array_roundoff(got[d], s[d], n_ops=n_ops, dtype=F64, label=f"df_uniform_state_{kernel}_{d}")
    # F = (U_b - J u)/(b dt): defect of J u against |U| amplified by 1/(b dt), b >= 1/4
    scale = 4.0 * max(abs(c) for c in vel) / DT
    assert_roundoff(
        _maxabs(force), scale=scale, n_ops=3 * st.kernel.support**2, dtype=F64, label=f"df_uniform_F_{kernel}"
    )


def test_no_active_marker_reduces_to_ssprk3():
    """Shu and Osher (1988): with no active marker the step is SSPRK3.

    Shu and Osher (1988): with every marker slot inactive the forcing vanishes and the step is SSPRK3 on the
    projected tendency (the extra per-stage projection of a solenoidal field is the identity).
    """
    m = _model()
    s = _state(m)
    body = _body()
    body = eqx.tree_at(lambda b: b.markers.active, body, jnp.zeros_like(body.markers.active))
    st = _stepper(2, body=body)
    got = _step_jit(st, m, s, 0.0, DT, PARAMS)
    want = eqx.filter_jit(SSPRK3().step)(m, s, None, 0.0, DT, PARAMS)[0]
    for d in range(2):
        assert_array_roundoff(got[d], want[d], n_ops=_n_step(m, st.kernel, 2), dtype=F64, label=f"df_ssprk3_{d}")
    assert _maxabs(_force_jit(st, m, s, 0.0, DT, PARAMS)) == 0.0


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_momentum_balance_and_immersed_force(kernel):
    """Newton's second law: momentum change equals dt times the spread marker force.

    Newton's second law for the fluid: on a periodic box the W-weighted momentum change over one step equals ``dt
    sum_k F_k Delta V_k`` (force conservation of ``S``, momentum conservation of the skew form and of the
    projection); ``ImmersedForce`` is the reaction ``-sum_k F_k Delta V_k`` on the body.
    """
    m = _model()
    s = _state(m)
    st = _stepper(1, kernel)
    s1 = _step_jit(st, m, s, 0.0, DT, PARAMS)
    force = _force_jit(st, m, s, 0.0, DT, PARAMS)
    w = st.body.weights[:, None]
    total = jnp.sum(w * force, axis=0)
    dmom = (m.conserved_totals(s1) - m.conserved_totals(s)) / DT
    h2 = math.prod(m.grid.spacing)
    n_faces = s[0].size
    obs = eqx.filter_jit(ImmersedForce(stepper=st, dt=DT, model=m))(s, 0.0, PARAMS)
    assert obs.shape == (2,)
    for d in range(2):
        scale = float(h2 * (jnp.sum(jnp.abs(s1[d])) + jnp.sum(jnp.abs(s[d]))) / DT + jnp.sum(jnp.abs(w * force)))
        n_ops = n_faces + _n_step(m, st.kernel, 1)
        assert_roundoff(
            abs(float(dmom[d] - total[d])), scale=scale, n_ops=n_ops, dtype=F64, label=f"df_mom_{kernel}_{d}"
        )
        assert_roundoff(
            abs(float(obs[d] + total[d])), scale=scale, n_ops=n_ops, dtype=F64, label=f"df_obs_{kernel}_{d}"
        )
    assert ImmersedForce.name == "immersed_force"
    assert _maxabs(total) > 1e-3  # a body in a moving fluid feels a force


@pytest.mark.slow
def test_forcing_iterations_reduce_slip():
    """Luo et al. (2007): multi-direct forcing iterations reduce the marker slip.

    Luo et al. (2007): multi-direct forcing drives ``J u~`` toward ``U_b``; the maximum marker slip after one step
    decreases from 1 to 3 to 5 iterations (fluid moving past a stationary circle).
    """
    m = _model()
    s = _state(m)
    slips = []
    for n_iter in (1, 3, 5):
        st = _stepper(n_iter)
        s1 = _step_jit(st, m, s, 0.0, DT, PARAMS)
        slips.append(_maxabs(_jvel(m, s1, st.body, st.kernel)))
    assert slips[2] < slips[1] < slips[0]


def _jps_matrix(m, body, kernel):
    """Dense ``J P S`` on the flattened (cap, 2) marker space (columns from the unit forces)."""
    cap = body.velocity.shape[0]

    def col(e):
        f = e.reshape(cap, 2)
        su = tuple(spread(f[:, d], body, kernel, m.grid, ("face0", "face1")[d]).data[..., 0] for d in range(2))
        return _jvel(m, m.projection(su).velocity, body, kernel).reshape(-1)

    return jax.vmap(col)(jnp.eye(2 * cap)).T


@pytest.mark.slow
def test_post_projection_slip_bound():
    """Richardson iteration on ``(J P S) F = r0 / (b dt)``: slip after the projection is ``-(I - J P S)^K r0``.

    Taira and Colonius (2007) projection operator ``J P S`` (doi:10.1016/j.jcp.2007.03.005), symmetric positive
    semi-definite by the adjointness of ``J`` and ``S`` and the orthogonality of ``P``. Each pass forces the
    projected predictor, so after ``K`` passes the marker slip of the projected step is exactly
    ``J u^{n+1} - U_b = -(I - J P S)^K r0`` with ``r0 = U_b - J P u~_3`` the slip of the projected last-stage
    predictor; hence ``|J u^{n+1} - U_b|_2 <= rho^K |r0|_2`` with ``rho = max |1 - lambda(J P S)| < 1``.
    """
    m = _model()
    s = _state(m)
    n_iter = 4
    st = _stepper(n_iter)
    body, kernel = st.body, st.kernel
    x = s
    for a, b, c in STAGES[:2]:  # transcription of stages 1-2
        rhs = m.explicit_rhs(x, c * DT, PARAMS)
        u = tuple(a * s0 + b * (xi + DT * ri) for s0, xi, ri in zip(s, x, rhs, strict=True))
        for _ in range(n_iter):
            f = (body.velocity - _jvel(m, m.projection(u).velocity, body, kernel)) / (b * DT)
            u = tuple(
                ud + b * DT * spread(f[:, d], body, kernel, m.grid, ("face0", "face1")[d]).data[..., 0]
                for d, ud in enumerate(u)
            )
        x = m.projection(u).velocity
    a, b, c = STAGES[2]  # stage-3 predictor
    rhs = m.explicit_rhs(x, c * DT, PARAMS)
    u = tuple(a * s0 + b * (xi + DT * ri) for s0, xi, ri in zip(s, x, rhs, strict=True))
    r0 = (body.velocity - _jvel(m, m.projection(u).velocity, body, kernel)).reshape(-1)
    a_mat = _jps_matrix(m, body, kernel)
    lam = jnp.linalg.eigvalsh(0.5 * (a_mat + a_mat.T))
    rho = float(jnp.max(jnp.abs(1.0 - lam)))
    want = -jnp.linalg.matrix_power(jnp.eye(r0.size) - a_mat, n_iter) @ r0
    got = (_jvel(m, _step_jit(st, m, s, 0.0, DT, PARAMS), body, kernel) - body.velocity).reshape(-1)
    assert_array_roundoff(got, want, n_ops=_n_step(m, kernel, n_iter), dtype=F64, label="df_post_projection_slip")
    assert rho < 1.0
    assert float(jnp.linalg.norm(got)) <= rho**n_iter * float(jnp.linalg.norm(r0))
    assert float(jnp.linalg.norm(r0)) > 1e-2  # nontrivial: fluid moves past the stationary circle


def _cg_stepper(n=8, matrix=False):
    """S1 option b stepper: CG force solve, matrix-free or on the assembled ``J P S``."""
    solver = CG(rtol=CG_RTOL, atol=CG_ATOL, max_steps=CG_MAX_STEPS)
    st = DirectForcingSSPRK3(body=_body(n), kernel=Peskin4(), n_forcing_iterations=1, force_solver=solver)
    if not matrix:
        return st
    a_mat = assemble_forcing_matrix(st, _model(n))
    return DirectForcingSSPRK3(
        body=st.body, kernel=st.kernel, n_forcing_iterations=1, force_solver=solver, forcing_matrix=a_mat
    )


@pytest.mark.slow
@pytest.mark.parametrize("matrix", [False, True])
def test_cg_force_solve_slip_at_solver_tolerance(matrix):
    """S1 option b, Taira and Colonius (2007): exact solve of ``(J P S) F = (U_b - J P u~)/(b dt)`` by CG.

    The step ends with ``J u^{n+1} - U_b = -b_3 dt r`` with ``r`` the CG residual of the last stage; lineax CG stops
    when every residual component is within the absolute plus relative tolerance, so with relative tolerance
    CG_RTOL zero the post-step slip is at most ``b_3 dt CG_ATOL`` (``b_3 = 2/3``) up to round-off, for the
    matrix-free operator and the assembled matrix.
    """
    m = _model()
    s = _state(m)
    st = _cg_stepper(matrix=matrix)
    s1 = _step_jit(st, m, s, 0.0, DT, PARAMS)
    act = st.body.markers.active[:, None]
    slip = float(jnp.max(jnp.where(act, jnp.abs(_jvel(m, s1, st.body, st.kernel) - st.body.velocity), 0.0)))
    excess = max(0.0, slip - (2.0 / 3.0) * DT * CG_ATOL)
    assert_roundoff(excess, scale=_maxabs(s1), n_ops=_n_step(m, st.kernel, 1), dtype=F64, label=f"df_cg_slip_{matrix}")
    passes = _step_jit(_stepper(1), m, s, 0.0, DT, PARAMS)
    assert _maxabs(_jvel(m, passes, st.body, st.kernel)) > 1e3 * slip  # one pass leaves a slip far above the solve


def test_assembled_forcing_matrix_is_symmetric():
    """``J P S`` is symmetric (``S`` is the weighted adjoint of ``J``, ``P`` an orthogonal projection, equal weights).

    Hand property: the assembled matrix equals its transpose to round-off and has a positive diagonal.
    """
    m = _model()
    st = _stepper(1)
    a_mat = assemble_forcing_matrix(st, m)
    cap = st.body.velocity.shape[0]
    assert a_mat.shape == (2 * cap, 2 * cap)
    assert_array_roundoff(a_mat, a_mat.T, n_ops=_n_step(m, st.kernel, 1), dtype=F64, label="df_jps_symmetric")
    assert float(jnp.min(jnp.diag(a_mat))) > 0.0


def _div_scale(g, u):
    """``max_i sum_d (|u_{d,i+1}| + |u_{d,i}|) / h_d`` on a periodic grid: summed term magnitudes of D u."""
    total = jnp.zeros(g.shape)
    for d, ud in enumerate(u):
        a = jnp.abs(ud)
        total = total + (jnp.roll(a, -1, axis=d) + a) / g.spacing[d]
    return float(jnp.max(total))


def test_step_is_discretely_solenoidal():
    """Each stage ends with the projection, so ``D u^{n+1} = 0`` to the FFT solve (Chorin 1968 projection)."""
    m = _model()
    s1 = _step_jit(_stepper(3), m, _state(m), 0.0, DT, PARAMS)
    div = _maxabs(m.projection.divergence(s1))
    assert_roundoff(div, scale=_div_scale(m.grid, s1), n_ops=_n_solve(m.grid), dtype=F64, label="df_div")


def _box(n=8):
    """Lid-driven unit box (no-slip walls, moving lid on the high side of axis 1), FFT Neumann projection."""
    g = StaggeredGrid(shape=(n, n), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(False, False), halo=1)
    wall = NoSlip((0.0, 0.0))
    bc = StaggeredVelocityBC(rules=((wall, wall), (wall, NoSlip((1.0, 0.0)))), order=2)
    pb = poisson_problem_for(g)
    proj = MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    return MACNavierStokes(grid=g, bc=bc, projection=proj, forcing=(), form="skew")


@pytest.mark.slow
def test_walled_box_keeps_boundary_data():
    """Section 2.2: the forcing never writes boundary-data faces of a walled box.

    Section 2.2: boundary-face slabs of the normal component are data; the forcing never writes them, and the step
    stays solenoidal on the interior (homogeneous Neumann projection).
    """
    m = _box()
    x0 = m.grid.coordinates("face0")
    u = 0.2 * jnp.sin(math.pi * x0[..., 0]) * jnp.sin(2.0 * math.pi * x0[..., 1])
    s = m.projection((u, jnp.zeros(m.grid.measure("face1").shape))).velocity
    st = _stepper(3)
    s1 = _step_jit(st, m, s, 0.0, DT, PARAMS)
    for k in (0, -1):  # the boundary-face slabs keep the input data (three convex stage combinations, a + b = 1)
        assert_array_roundoff(s1[0][k], s[0][k], n_ops=6, dtype=F64, label="df_box_bnd0")
        assert_array_roundoff(s1[1][:, k], s[1][:, k], n_ops=6, dtype=F64, label="df_box_bnd1")
    div = _maxabs(m.projection.divergence(s1))
    scale = 2.0 * _maxabs(s1) * sum(1.0 / h for h in m.grid.spacing)
    assert_roundoff(div, scale=scale, n_ops=_n_solve(m.grid), dtype=F64, label="df_box_div")
    assert _maxabs(_force_jit(st, m, s, 0.0, DT, PARAMS)) > 0.0


@pytest.mark.slow
def test_inactive_slots_are_ignored():
    """Inactive marker slots contribute no force (masked transfer, section 5.2).

    Inactive marker slots (with a nonzero prescribed velocity) contribute no force: the step equals the step with
    the active markers only, and their force rows are zero.
    """
    m = _model()
    s = _state(m)
    nm = int(_body().markers.active.sum())
    big = _body(capacity=nm + 5)
    big = eqx.tree_at(lambda b: b.velocity, big, big.velocity.at[nm:].set(3.0))
    a = _step_jit(_stepper(2, body=big), m, s, 0.0, DT, PARAMS)
    b = _step_jit(_stepper(2), m, s, 0.0, DT, PARAMS)
    for d in range(2):
        assert_array_roundoff(a[d], b[d], n_ops=_n_step(m, Peskin4(), 2), dtype=F64, label=f"df_inactive_{d}")
    assert _maxabs(_force_jit(_stepper(2, body=big), m, s, 0.0, DT, PARAMS)[nm:]) == 0.0


def _bad_iterations():
    _stepper(0)


def _bad_init():
    _stepper().init(F.LinearDecay(), jnp.linspace(0.5, 1.5, 4), 0.0, DT, {"k": 1.0})


def _bad_step():
    _stepper().step(F.LinearDecay(), jnp.linspace(0.5, 1.5, 4), None, 0.0, DT, {"k": 1.0})


def _bad_matrix_without_solver():
    st = _stepper()
    DirectForcingSSPRK3(
        body=st.body, kernel=st.kernel, n_forcing_iterations=1, forcing_matrix=jnp.eye(2 * st.body.velocity.shape[0])
    )


def _bad_matrix_shape():
    st = _stepper()
    DirectForcingSSPRK3(
        body=st.body,
        kernel=st.kernel,
        n_forcing_iterations=1,
        force_solver=CG(rtol=CG_RTOL, atol=CG_ATOL),
        forcing_matrix=jnp.eye(3),
    )


BAD = {
    "matrix_without_solver": (_bad_matrix_without_solver, "forcing_matrix requires force_solver"),
    "matrix_shape": (_bad_matrix_shape, "forcing_matrix must have shape"),
    "n_forcing_iterations": (_bad_iterations, "n_forcing_iterations"),
    "init_model": (_bad_init, r"AbstractProjectionModel.*LinearDecay"),
    "step_model": (_bad_step, r"AbstractProjectionModel.*LinearDecay"),
}


@pytest.mark.parametrize("rule", list(BAD))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules: ``n_forcing_iterations < 1``; model type; forcing matrix: solver, shape."""
    fn, match = BAD[rule]
    with pytest.raises(ValueError, match=match):
        fn()


def test_init_returns_none():
    """The stepper keeps no state between steps (``AbstractTimeStepper[PyTree, None]``)."""
    m = _model()
    assert _stepper().init(m, _state(m), 0.0, DT, PARAMS) is None


@pytest.mark.slow
def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: float32 state, body and force stay float32; jit and eager steps agree to round-off."""
    m = _model(8)
    s32 = _state(m, jnp.float32)
    st32 = _stepper(2, n=8, body=_body(8, dtype=jnp.float32))
    out32 = _step_jit(st32, m, s32, 0.0, DT, PARAMS)
    f32 = _force_jit(st32, m, s32, 0.0, DT, PARAMS)
    obs32 = ImmersedForce(stepper=st32, dt=DT, model=m)(s32, 0.0, PARAMS)
    assert all(a.dtype == jnp.float32 for a in (*out32, f32, obs32))
    s = _state(m)
    st = _stepper(2, n=8, body=_body(8))
    eager = st.step(m, s, None, 0.0, DT, PARAMS)[0]
    jitted = _step_jit(st, m, s, 0.0, DT, PARAMS)
    for d in range(2):
        assert_array_roundoff(jitted[d], eager[d], n_ops=_n_step(m, st.kernel, 2), dtype=F64, label=f"df_jit_{d}")
    assert eager[0].shape == s[0].shape
    assert eager[1].shape == s[1].shape
    assert f32.shape == (st32.body.weights.shape[0], 2)


def test_vmap_matches_loop():
    """Batching over viscosities with jax.vmap equals the per-case loop (shape contract under vmap)."""
    m = _model(8)
    s = _state(m)
    st = _stepper(2, n=8, body=_body(8))
    nus = jnp.asarray([0.02, 0.05])

    def one(nu):
        return st.step(m, s, None, 0.0, DT, {"nu": nu})[0]

    out = eqx.filter_jit(jax.vmap(one))(nus)
    assert out[0].shape == (2, *s[0].shape)
    for k in range(2):
        ref = _step_jit(st, m, s, 0.0, DT, {"nu": nus[k]})
        for d in range(2):
            assert_array_roundoff(out[d][k], ref[d], n_ops=_n_step(m, st.kernel, 2), dtype=F64, label="df_vmap")


@pytest.mark.slow
def test_check_grads():
    """Section 8: check_grads (fwd and rev) of the step and of the marker force.

    Section 8: forward and reverse derivatives of one step in the state and ``nu`` (linear transfer operators, fixed
    iteration count, FFT projection), and of the marker force in the marker positions (C1 kernels).
    """
    m = _model(8)
    s = _state(m)
    st = _stepper(2, n=8, body=_body(8))

    def one_step(u, v, nu):
        return st.step(m, (jnp.asarray(u), jnp.asarray(v)), None, 0.0, DT, {"nu": jnp.asarray(nu)})[0]

    check_grads(jax.jit(one_step), (*s, jnp.asarray(NU)), order=1, modes=["fwd", "rev"])

    def force_of_positions(pos):
        body = eqx.tree_at(lambda b: b.markers.positions, st.body, jnp.asarray(pos))
        return eqx.tree_at(lambda x: x.body, st, body).marker_force(m, s, 0.0, DT, PARAMS)

    # off grid lines: at |r| = 1 exactly the kernels' jnp.clip breakpoints give a one-sided half derivative
    pos = st.body.markers.positions + jnp.asarray([0.0123, 0.0071])
    check_grads(jax.jit(force_of_positions), (pos,), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted steps with the same shapes and dtypes trace once."""
    m = _model(8)
    s = _state(m)
    st = _stepper(1, n=8, body=_body(8))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def step(x, nu):
        return st.step(m, x, None, 0.0, DT, {"nu": nu})[0]

    for k in range(3):
        step(s, jnp.asarray(NU + 0.01 * k))
    assert np.isfinite(float(step(s, jnp.asarray(NU))[0][0, 0]))

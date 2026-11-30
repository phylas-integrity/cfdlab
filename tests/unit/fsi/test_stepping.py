"""Unit tests of cfdlab.fsi.stepping (contract docs/design/phase-7F.md revision 2, sections 3.3 and 4).

``PartitionedMidpoint`` advances a strongly coupled Dirichlet-Neumann step: the interface fixed point
``x = F(x)``, ``F(x) = S(L(x))``, is solved by ``solve_interface``, then one more fluid and structure solve at the
converged ``x*`` gives ``s^{n+1}`` and the ``StepRecord`` (kinematic defect ``||F(x*) - x*||_2``, the two interface
works and the structure energy change). Checked: the hand value of a scalar coupled midpoint step (a spring-like
fluid on a rigid body, Gauss-Seidel slope -1, IQN-ILS exact after one update; Degroote, Bathe and Vierendeels 2009,
doi:10.1016/j.compstruc.2008.11.013), the record definitions against independent partition calls, the coupling exit
criterion, ``run_partitioned`` against a step loop and ``cfdlab.time.integrate``, the registry row of section 4, and
the D4 checklist (shape and dtype incl. vmap, jit equals eager, float32 stays float32, ValueError rules, int config,
check_grads, no retracing).
"""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.core.interfaces import AbstractModel, AbstractTimeStepper, SnapshotRecorder
from cfdlab.fsi.ale1d import ALEAcoustics1D
from cfdlab.fsi.base import AbstractFluidPartition, CouplingSolution, FSIState
from cfdlab.fsi.coupling import COUPLING_ATOL, COUPLING_MAX_ITER, COUPLING_RTOL, IQNILS, ConstantRelaxation
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.fsi.stepping import FSI_ROWS, PartitionedFSIModel, PartitionedMidpoint, StepRecord, run_partitioned
from cfdlab.linalg.dense import DenseLU
from cfdlab.testing.fixtures import LinearDecay
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.unit

PARAMS = None
KEY = "fsi1d.acoustics.ale.piston.iqnils"
NEGATIVE_RTOL = -COUPLING_RTOL  # an invalid solver setting for the ValueError case
# coupling solver settings (they configure the solver, they are not assertion tolerances)
F32_RTOL = 1.0e-5
F32_ATOL_SCALE = 1.0e8  # times COUPLING_ATOL: 1e-6 in float32 interface units
INT_RTOL, INT_ATOL = 0, 1  # integer settings for the coercion case


class _SpringFluid(AbstractFluidPartition):
    """Test stand-in fluid: load ``L = -a x1`` on the structure; the fluid state is the last load."""

    a: float = eqx.field(static=True, converter=float)

    def solve(self, fs, x0, x1, dt, params):
        load = -self.a * x1
        return load, load

    def interface_work(self, fs, fs1, x0, x1, dt, params):
        return jnp.vdot(fs1, x1 - x0)

    def ops_per_solve(self):
        return 2


def _stepper(acc=None, *, rtol=COUPLING_RTOL, scale=1.0, max_iter=COUPLING_MAX_ITER):
    return PartitionedMidpoint(
        accelerator=IQNILS(0.5, 4) if acc is None else acc,
        adjoint_solver=DenseLU(throw=False),
        rtol=rtol,
        atol=COUPLING_ATOL * scale,
        max_iter=max_iter,
    )


def _toy(dtype=jnp.float64):
    """Rigid body ``m = 2, k = 4, c = 0`` under ``L = -6 x``; ``X^n = 1``, ``V^n = 0``."""
    model = PartitionedFSIModel(fluid=_SpringFluid(6.0), structure=SpringMountedRigidBody(2.0, 4.0, 0.0, 1))
    s = FSIState(fluid=jnp.zeros(1, dtype), structure=(jnp.ones(1, dtype), jnp.zeros(1, dtype)))
    return model, s


def _smoke() -> Any:
    """Smoke case of the row (typed ``Any``: ``Case`` holds the abstract model and stepper types)."""
    return registry.get(KEY).smoke_case()


def _bound(x, scale=1.0):
    """Exit bound ``B = atol + rtol ||x||_2`` of the coupling test."""
    return COUPLING_ATOL * scale + COUPLING_RTOL * float(np.linalg.norm(np.asarray(x)))


# ---------------------------------------------------------------------------------------------------------------
# class rules and the registry row


def test_classes_are_final():
    """Abstract/final rule: the model and the stepper implement every abstract member of their interfaces."""
    assert issubclass(PartitionedFSIModel, AbstractModel)
    assert issubclass(PartitionedMidpoint, AbstractTimeStepper)
    for cls in (PartitionedFSIModel, PartitionedMidpoint):
        assert not getattr(cls, "__abstractmethods__", frozenset())
    assert PartitionedMidpoint.order == 2


def test_registry_row_metadata():
    """Section 4: one row with the declared key, family, equations, AD modes, orders, invariants and dtypes."""
    assert len(FSI_ROWS) == 1
    assert registry.keys().count(KEY) == 1
    assert registry.get(KEY) is FSI_ROWS[0]
    m = FSI_ROWS[0].metadata
    assert m is PartitionedFSIModel.metadata
    assert (m.key, m.family, m.equations) == (KEY, "fsi", "acoustics1d_piston")
    assert m.ad_modes == frozenset({"jvp", "vjp_implicit"})
    assert (m.space_order, m.time_order) == (2, 2)
    assert m.invariants == frozenset({"dt_independence"})
    assert m.dtypes_verified == frozenset({"float64"})
    assert FSI_ROWS[0].refine is None
    assert [e.metadata.key for e in registry.select(family="fsi")] == [KEY]


def test_smoke_case_configuration():
    """Section 4 smoke, amendment 7: n = 8 cells, dt = 0.5 h / c, 4 steps, IQN-ILS(0.5, 4), dense LU, |d0| = eps L_0."""
    case = _smoke()
    assert isinstance(case.model, PartitionedFSIModel)
    assert isinstance(case.model.fluid, ALEAcoustics1D)
    assert isinstance(case.model.structure, SpringMountedRigidBody)
    fluid = case.model.fluid
    assert fluid.n_cells == 8
    assert case.dt == 0.5 * (fluid.length0 / fluid.n_cells) / fluid.c
    assert case.n_steps == 4
    acc = case.stepper.accelerator
    assert isinstance(acc, IQNILS)
    assert (acc.omega0, acc.history) == (0.5, 4)
    assert isinstance(case.stepper.adjoint_solver, DenseLU)
    q, (x, v) = case.state0.fluid, case.state0.structure
    assert q.shape == (8, 2)
    assert x.shape == (1,)
    assert v.shape == (1,)
    assert q.dtype == x.dtype == jnp.float64
    assert_roundoff(abs(float(x[0])) - 1e-6 * fluid.length0, scale=1e-6, n_ops=8, dtype="float64", label="eps")
    assert np.isfinite(float(case.objective(case.state0)))


def test_model_has_no_semi_discrete_form():
    """Section 3.3: explicit_rhs and implicit_rhs raise TypeError; max_stable_dt is +inf; no conserved totals."""
    case = _smoke()
    for rhs in (case.model.explicit_rhs, case.model.implicit_rhs):
        with pytest.raises(TypeError, match="advance with PartitionedMidpoint"):
            rhs(case.state0, 0.0, case.params)
    assert float(case.model.max_stable_dt(case.state0, case.params)) == np.inf
    totals = case.model.conserved_totals(case.state0)
    assert totals.shape == (0,)


def test_ops_per_step_formula():
    """Section 3.3: ``ops_per_step = (fluid.ops_per_solve + structure.ops_per_solve) COUPLING_MAX_ITER``."""
    case = _smoke()
    m = case.model
    assert m.ops_per_step() == (m.fluid.ops_per_solve() + m.structure.ops_per_solve()) * COUPLING_MAX_ITER
    assert m.ops_per_step() == (40 * 8 + 15) * 100


# ---------------------------------------------------------------------------------------------------------------
# one coupled step


def test_step_hand_value():
    """Coupled midpoint by hand: ``m = 2, k = 4, c = 0, dt = 1, X^n = 1, V^n = 0``, fluid load ``L = -6 X^{n+1}``.

    The rigid step gives ``V^{n+1} = (L - 4) / 3`` and ``X^{n+1} = 1 + V^{n+1} / 2``, so ``F(x) = 1/3 - x`` (slope
    -1) and the fixed point is ``X = 1/6``, ``V = -5/3``. IQN-ILS starts at the predictor ``x_0 = 1``,
    ``r_0 = -5/3``, ``x_1 = x_0 + 0.5 r_0 = 1/6``: exact after one update.
    """
    model, s = _toy()
    s1, sol, rec = _stepper().step_with_coupling(model, s, 0.0, 1.0, PARAMS)
    x1, v1 = s1.structure
    assert_roundoff(float(x1[0]) - 1.0 / 6.0, scale=1.0, n_ops=16, dtype="float64", label="hand.X")
    assert_roundoff(float(v1[0]) + 5.0 / 3.0, scale=2.0, n_ops=16, dtype="float64", label="hand.V")
    assert_roundoff(float(s1.fluid[0]) + 1.0, scale=1.0, n_ops=16, dtype="float64", label="hand.L")
    assert bool(sol.converged)
    assert int(sol.n_iter) == 1
    assert isinstance(sol, CouplingSolution)
    assert isinstance(rec, StepRecord)


def test_gauss_seidel_does_not_converge_on_slope_minus_one():
    """``F(x) = 1/3 - x`` has ``F_x = -1``: plain substitution oscillates with period 2 and never meets the test."""
    model, s = _toy()
    _, sol, _ = _stepper(ConstantRelaxation(1.0), max_iter=12).step_with_coupling(model, s, 0.0, 1.0, PARAMS)
    assert not bool(sol.converged)
    assert int(sol.n_iter) == 12


@pytest.mark.slow  # measured 21.4 s on the loaded laptop (2026-11-28); decided at the step 23 idle re-time
def test_step_record_definitions():
    """Section 3.3 record, recomputed from independent partition calls at the returned ``x*`` (piston smoke step).

    ``kinematic_defect = ||x* - S(L(x*))||_2`` is at most the exit bound ``B``; ``work_fluid`` is
    ``fluid.interface_work``; ``work_structure = L . (x^{n+1} - x^n)``; ``energy_change = E_s^{n+1} - E_s^n``.
    """
    case = _smoke()
    m, s, dt = case.model, case.state0, case.dt
    s1, sol, rec = case.stepper.step_with_coupling(m, s, 0.0, dt, case.params)
    xn = m.structure.interface_displacement(s.structure)
    fs1, load = eqx.filter_jit(m.fluid.solve)(s.fluid, xn, sol.x, dt, case.params)
    ss1 = m.structure.solve(s.structure, load, dt, case.params)
    xs = m.structure.interface_displacement(ss1)
    assert_array_roundoff(s1.fluid, fs1, n_ops=1, dtype="float64", label="rec.fluid")
    assert_array_roundoff(s1.structure[0], ss1[0], n_ops=1, dtype="float64", label="rec.X")
    defect = float(jnp.linalg.norm(sol.x - xs))
    assert_roundoff(float(rec.kinematic_defect) - defect, scale=defect, n_ops=4, dtype="float64", label="kin")
    assert_roundoff(max(0.0, defect - _bound(sol.x, 1e-6)), scale=1e-6, n_ops=4, dtype="float64", label="kin.bound")
    wf = float(m.fluid.interface_work(s.fluid, fs1, xn, sol.x, dt, case.params))
    ws = float(jnp.vdot(load, xs - xn))
    de = float(m.structure.energy(ss1, case.params) - m.structure.energy(s.structure, case.params))
    for name, got, ref in (("wf", rec.work_fluid, wf), ("ws", rec.work_structure, ws), ("de", rec.energy_change, de)):
        assert_roundoff(float(got) - ref, scale=abs(ref), n_ops=8, dtype="float64", label=f"rec.{name}")
    assert bool(sol.converged)
    assert int(sol.n_iter) <= 2  # IQN-ILS on a one-dimensional affine map: exact after at most n_if + 1 updates


def test_step_is_step_with_coupling():
    """``init`` returns ``None`` and ``step`` returns the state of ``step_with_coupling`` and ``None``."""
    case = _smoke()
    st = case.stepper
    assert st.init(case.model, case.state0, 0.0, case.dt, case.params) is None
    s1, ss1 = st.step(case.model, case.state0, None, 0.0, case.dt, case.params)
    ref, _, _ = st.step_with_coupling(case.model, case.state0, 0.0, case.dt, case.params)
    assert ss1 is None
    for a, b in zip(jax.tree.leaves(s1), jax.tree.leaves(ref), strict=True):
        assert_array_roundoff(a, b, n_ops=1, dtype="float64", label="step")


def test_step_rejects_other_models():
    """The stepper advances only a ``PartitionedFSIModel`` (TypeError otherwise)."""
    _, s = _toy()
    other: Any = LinearDecay()
    with pytest.raises(TypeError, match="PartitionedFSIModel"):
        _stepper().step_with_coupling(other, s, 0.0, 1.0, PARAMS)


# ---------------------------------------------------------------------------------------------------------------
# run_partitioned


def test_run_partitioned_equals_step_loop():
    """``run_partitioned`` (a ``lax.scan``) equals a Python loop of ``step_with_coupling``; records are stacked."""
    case = _smoke()
    n = 4
    final, recs, sols = run_partitioned(case.model, case.stepper, case.state0, case.dt, n, case.params)
    s, kin = case.state0, []
    for k in range(n):
        s, _, rec = case.stepper.step_with_coupling(case.model, s, k * case.dt, case.dt, case.params)
        kin.append(float(rec.kinematic_defect))
    for a, b in zip(jax.tree.leaves(final), jax.tree.leaves(s), strict=True):
        assert_array_roundoff(a, b, n_ops=n * case.model.ops_per_step(), dtype="float64", label="scan.state")
    assert recs.kinematic_defect.shape == (n,)
    assert recs.work_fluid.shape == recs.work_structure.shape == recs.energy_change.shape == (n,)
    assert sols.x.shape == (n, 1)
    assert sols.n_iter.shape == (n,)
    assert bool(jnp.all(sols.converged))
    for k in range(n):
        got, ref = float(recs.kinematic_defect[k]), kin[k]
        assert_roundoff(got - ref, scale=max(ref, _bound(sols.x[k], 1e-6)), n_ops=4, dtype="float64", label=f"kin.{k}")


@pytest.mark.slow  # measured 11.4 s on the loaded laptop (2026-11-28); decided at the step 23 idle re-time
def test_run_partitioned_equals_integrate():
    """The registry path ``cfdlab.time.integrate`` and ``run_partitioned`` give the same final state."""
    case = _smoke()
    final, _, _ = run_partitioned(case.model, case.stepper, case.state0, case.dt, case.n_steps, case.params)
    ref, _ = integrate(
        case.model,
        case.stepper,
        case.state0,
        t0=0.0,
        dt=case.dt,
        n_snapshots=1,
        recorder=SnapshotRecorder((), case.n_steps),
        params=case.params,
    )
    n_ops = case.n_steps * case.model.ops_per_step()
    for a, b in zip(jax.tree.leaves(final), jax.tree.leaves(ref), strict=True):
        assert_array_roundoff(a, b, n_ops=n_ops, dtype="float64", label="integrate")


def test_run_partitioned_rejects_nonpositive_steps():
    """``run_partitioned`` needs ``n_steps >= 1`` (ValueError)."""
    model, s = _toy()
    with pytest.raises(ValueError, match="n_steps must"):
        run_partitioned(model, _stepper(), s, 1.0, 0, PARAMS)


# ---------------------------------------------------------------------------------------------------------------
# D4 checklist


_INVALID = {
    "rtol_negative": lambda: _stepper(rtol=NEGATIVE_RTOL),
    "atol_nonpositive": lambda: _stepper(scale=0.0),
    "max_iter_below_one": lambda: _stepper(max_iter=0),
}


@pytest.mark.parametrize("rule", sorted(_INVALID))
def test_invalid_config_raises(rule):
    """Each value-range rule of the stepper (the ``solve_interface`` rules of section 3.2) raises ValueError."""
    with pytest.raises(ValueError, match="must"):
        _INVALID[rule]()


def test_int_config_accepted():
    """Integer static configuration is coerced to float (section 2.1)."""
    st = PartitionedMidpoint(
        accelerator=IQNILS(1, 2), adjoint_solver=DenseLU(throw=False), rtol=INT_RTOL, atol=INT_ATOL, max_iter=3
    )
    assert isinstance(st.rtol, float)
    assert isinstance(st.atol, float)
    assert (st.rtol, st.atol, st.max_iter) == (0.0, 1.0, 3)


def test_jit_equals_eager():
    """One coupled step under ``eqx.filter_jit`` equals the eager step (same operations, round-off)."""
    model, s = _toy()
    st = _stepper()
    eager = st.step_with_coupling(model, s, 0.0, 1.0, PARAMS)[0]
    jitted = eqx.filter_jit(st.step_with_coupling)(model, s, 0.0, 1.0, PARAMS)[0]
    for a, b in zip(jax.tree.leaves(jitted), jax.tree.leaves(eager), strict=True):
        assert_array_roundoff(a, b, n_ops=16, dtype="float64", label="jit")


def test_float32_stays_float32():
    """A float32 coupled state stays float32 through the step, the record and the coupling solution."""
    model, s = _toy(jnp.float32)
    s1, sol, rec = _stepper(rtol=F32_RTOL, scale=F32_ATOL_SCALE).step_with_coupling(model, s, 0.0, 1.0, PARAMS)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(s1))
    assert sol.x.dtype == jnp.float32
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(rec))
    assert bool(sol.converged)


def test_vmap_over_states():
    """``jax.vmap`` over a batch of initial displacements equals the per-sample coupled steps (shape and value)."""
    model, s = _toy()
    st = _stepper()
    xs = jnp.asarray([[1.0], [0.5], [-2.0]])

    def one(x):
        return st.step_with_coupling(model, FSIState(fluid=s.fluid, structure=(x, s.structure[1])), 0.0, 1.0, None)[0]

    batched = jax.vmap(one)(xs)
    assert batched.structure[0].shape == (3, 1)
    assert batched.fluid.shape == (3, 1)
    for i in range(3):
        single = one(xs[i])
        assert_array_roundoff(batched.structure[0][i], single.structure[0], n_ops=16, dtype="float64", label="vmap")


@pytest.mark.slow  # measured 13.6 s on the loaded laptop (2026-11-28); decided at the step 23 idle re-time
def test_check_grads_forward_and_reverse():
    """``check_grads`` (finite differences, order 1, modes fwd and rev) of the coupled step in the initial state."""
    model, s = _toy()
    st = _stepper()

    def f(x, v):
        out = st.step_with_coupling(model, FSIState(fluid=s.fluid, structure=(x, v)), 0.0, 1.0, PARAMS)[0]
        return out.structure[0] + 0.5 * out.structure[1]

    check_grads(f, (jnp.asarray([0.7]), jnp.asarray([0.2])), order=1, modes=("fwd", "rev"))


def test_no_retracing_on_equal_shapes():
    """Repeated jitted steps with equal shapes and configuration trace once."""
    model, s = _toy()
    st = _stepper()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(x):
        return st.step_with_coupling(model, FSIState(fluid=s.fluid, structure=(x, s.structure[1])), 0.0, 1.0, None)

    for v in (0.0, 1.0, 2.0):
        jax.block_until_ready(run(jnp.full(1, v)))

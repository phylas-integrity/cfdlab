"""Unit tests of cfdlab.fsi.rigid (contract docs/design/phase-7F.md revision 2, section 3.9).

``SpringMountedRigidBody`` advances ``m X'' + c X' + k X = L`` by the implicit midpoint rule (Hairer, Lubich and
Wanner 2006, doi:10.1007/3-540-30666-8). Checked: hand values, the two discrete midpoint equations and the exact
structure energy identity ``E^{n+1} - E^n = dt (L - c V)^{n+1/2} . V^{n+1/2}`` to round-off, second-order
convergence to the exact free oscillation, and the D4 checklist (shape and dtype incl. vmap, jit equals eager,
ValueError rules, int config, check_grads, no retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fsi.base import AbstractStructurePartition, InterfaceVector, Load
from cfdlab.fsi.rigid import SpringMountedRigidBody
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

PARAMS = None


def _body(ndim=2, mass=1.5, stiffness=3.0, damping=0.4):
    return SpringMountedRigidBody(mass=mass, stiffness=stiffness, damping=damping, ndim=ndim)


def _random(ndim, seed, dtype=jnp.float64):
    kx, kv, kl = jax.random.split(jax.random.key(seed), 3)
    x = jax.random.normal(kx, (ndim,), dtype)
    v = jax.random.normal(kv, (ndim,), dtype)
    load: Load = jax.random.normal(kl, (ndim,), dtype)
    return (x, v), load


def test_is_final_structure_partition():
    """Abstract/final rule: the rigid body implements every abstract method of AbstractStructurePartition."""
    assert issubclass(SpringMountedRigidBody, AbstractStructurePartition)
    assert not getattr(SpringMountedRigidBody, "__abstractmethods__", frozenset())
    assert isinstance(_body(), AbstractStructurePartition)


@pytest.mark.parametrize(("damping", "v1", "x1"), [(0.0, -1.0, 0.5), (2.0, -0.75, 0.625)], ids=["undamped", "damped"])
def test_solve_hand_value(damping, v1, x1):
    """Implicit midpoint by hand: m = 2, k = 4, dt = 1, X^n = 1, V^n = 0, L = 1.

    ``V^{n+1} (m + c dt/2 + k dt^2/4) = V^n (m - c dt/2 - k dt^2/4) + dt (L - k X^n)``: for ``c = 0`` it is
    ``3 V = -3``, so ``V = -1``, ``X = 1 + (0 - 1)/2 = 1/2``; for ``c = 2`` it is ``4 V = -3``, ``V = -3/4``,
    ``X = 1 - 3/8 = 5/8``. All values are exact binary fractions.
    """
    body = SpringMountedRigidBody(mass=2.0, stiffness=4.0, damping=damping, ndim=1)
    x, v = body.solve((jnp.asarray([1.0]), jnp.asarray([0.0])), jnp.asarray([1.0]), 1.0, PARAMS)
    assert float(v[0]) == v1
    assert float(x[0]) == x1


def test_accessors_hand_value():
    """Section 3.9: interface displacement is X, the predictor is X + dt V, energy is m|V|^2/2 + k|X|^2/2.

    With ``X = (1, 2)``, ``V = (2, -1)``, ``m = 1.5``, ``k = 3``, ``dt = 1/2``: predictor ``(2, 3/2)``, energy
    ``1.5 * 5 / 2 + 3 * 5 / 2 = 11.25``.
    """
    body = _body()
    ss = (jnp.asarray([1.0, 2.0]), jnp.asarray([2.0, -1.0]))
    assert np.array_equal(np.asarray(body.interface_displacement(ss)), [1.0, 2.0])
    assert np.array_equal(np.asarray(body.predict(ss, 0.5)), [2.0, 1.5])
    assert float(body.energy(ss, PARAMS)) == 11.25
    assert isinstance(body.ops_per_solve(), int)
    assert body.ops_per_solve() > 0


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_midpoint_equations(ndim, seed):
    """Discrete law of section 3.9: both midpoint equations hold to round-off per component.

    ``X^{n+1} - X^n = dt V^{n+1/2}`` and ``m (V^{n+1} - V^n) = dt (-k X^{n+1/2} - c V^{n+1/2} + L^{n+1/2})``.
    """
    body, dt = _body(ndim), 0.3
    ss, load = _random(ndim, seed)
    x1, v1 = body.solve(ss, load, dt, PARAMS)
    x0, v0 = ss
    xm, vm = 0.5 * (x0 + x1), 0.5 * (v0 + v1)
    kin = np.asarray(x1 - x0 - dt * vm)
    assert_roundoff(
        float(np.max(np.abs(kin))),
        scale=float(jnp.max(jnp.abs(x1) + jnp.abs(x0) + dt * jnp.abs(vm))),
        n_ops=body.ops_per_solve() + 4,
        dtype="float64",
        label=f"rigid.kinematic[{ndim},{seed}]",
    )
    rhs = dt * (-body.stiffness * xm - body.damping * vm + load)
    dyn = np.asarray(body.mass * (v1 - v0) - rhs)
    scale = (
        jnp.abs(body.mass * v1)
        + jnp.abs(body.mass * v0)
        + dt * (body.stiffness * jnp.abs(xm) + body.damping * jnp.abs(vm) + jnp.abs(load))
    )
    assert_roundoff(
        float(np.max(np.abs(dyn))),
        scale=float(jnp.max(scale)),
        n_ops=body.ops_per_solve() + 8,
        dtype="float64",
        label=f"rigid.dynamic[{ndim},{seed}]",
    )


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_energy_identity(ndim, seed):
    """Energy identity of the midpoint rule holds to round-off.

    ``E^{n+1} - E^n = dt (L - c V^{n+1/2}) . V^{n+1/2}``, scale the sum of the magnitudes of the four terms.
    """
    body, dt = _body(ndim), 0.3
    ss, load = _random(ndim, seed)
    ss1 = body.solve(ss, load, dt, PARAMS)
    vm = 0.5 * (ss[1] + ss1[1])
    e0, e1 = body.energy(ss, PARAMS), body.energy(ss1, PARAMS)
    w_load, w_damp = dt * jnp.vdot(load, vm), dt * body.damping * jnp.vdot(vm, vm)
    defect = float(e1 - e0 - w_load + w_damp)
    assert_roundoff(
        defect,
        scale=float(jnp.abs(e1) + jnp.abs(e0) + jnp.abs(w_load) + jnp.abs(w_damp)),
        n_ops=10 * ndim + body.ops_per_solve(),
        dtype="float64",
        label=f"rigid.energy_identity[{ndim},{seed}]",
    )


def _rollout(body, ss, load, dt, n):
    def step(_, s):
        return body.solve(s, load, dt, PARAMS)

    return eqx.filter_jit(lambda s: jax.lax.fori_loop(0, n, step, s))(ss)


def test_second_order_free_oscillation():
    """Implicit midpoint is second order: forced damped oscillation ``m X'' + c X' + k X = L`` with constant L.

    Exact solution with ``X(0) = 1``, ``V(0) = 0``, ``omega_d = sqrt(k/m - (c/2m)^2)``, ``gamma = c / 2m``:
    ``X = X_s + (1 - X_s) e^{-gamma t} (cos(omega_d t) + gamma / omega_d sin(omega_d t))``, ``X_s = L / k``.
    Error at ``t = 1`` over ``dt = 1/16 .. 1/128``.
    """
    m, k, c, lv = 1.5, 3.0, 0.4, 0.6
    body = SpringMountedRigidBody(mass=m, stiffness=k, damping=c, ndim=1)
    g = c / (2 * m)
    wd = np.sqrt(k / m - g**2)
    xs = lv / k
    exact = xs + (1 - xs) * np.exp(-g) * (np.cos(wd) + g / wd * np.sin(wd))
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        x, _ = _rollout(body, (jnp.asarray([1.0]), jnp.asarray([0.0])), jnp.asarray([lv]), 1.0 / n, n)
        hs.append(1.0 / n)
        errs.append(abs(float(x[0]) - exact))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label="rigid.midpoint_order")


INVALID = {
    "mass_positive": (lambda: _body(mass=0.0), "mass"),
    "stiffness_nonnegative": (lambda: _body(stiffness=-1.0), "stiffness"),
    "damping_nonnegative": (lambda: _body(damping=-0.1), "damping"),
    "ndim_1_or_2": (lambda: _body(ndim=3), "ndim"),
    "state_shape": (lambda: _body(ndim=2).solve((jnp.zeros(1), jnp.zeros(1)), jnp.zeros(1), 0.1, PARAMS), "ndim"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.9 (m > 0, k >= 0, c >= 0, ndim in {1, 2}, state of length ndim) raise."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_int_config_accepted():
    """Int static config is coerced to float and an int ``dt`` (ScalarLike) gives the float result bitwise."""
    body = SpringMountedRigidBody(mass=2, stiffness=4, damping=0, ndim=1)
    assert isinstance(body.mass, float)
    assert isinstance(body.stiffness, float)
    assert isinstance(body.damping, float)
    ss = (jnp.asarray([1.0]), jnp.asarray([0.0]))
    a = body.solve(ss, jnp.asarray([1.0]), 1, PARAMS)
    b = body.solve(ss, jnp.asarray([1.0]), 1.0, PARAMS)
    assert all(bool(jnp.array_equal(p, q)) for p, q in zip(a, b, strict=True))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_jit_eager_dtype(dtype):
    """D4 checklist: jit equals eager and the dtype is preserved (float32 stays float32) for every method."""
    body = _body()
    ss, load = _random(2, 3, dtype)
    eager = (body.solve(ss, load, 0.25, PARAMS), body.predict(ss, 0.25), body.energy(ss, PARAMS))
    jitted = eqx.filter_jit(lambda b, s, ld: (b.solve(s, ld, 0.25, PARAMS), b.predict(s, 0.25), b.energy(s, PARAMS)))(
        body, ss, load
    )
    for p, q in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert p.dtype == q.dtype == dtype
        assert_array_roundoff(p, q, n_ops=body.ops_per_solve(), dtype=np.dtype(dtype).name, label="rigid.jit_eager")
    x: InterfaceVector = body.interface_displacement(jitted[0])
    assert x.shape == (2,)
    assert x.dtype == dtype


def test_vmap_batch():
    """D4 checklist: vmap over a batch of states and loads equals the per-sample solve, shapes ``(batch, ndim)``."""
    body = _body()
    xs = jnp.arange(6.0).reshape(3, 2)
    vs = -0.5 * xs
    loads = jnp.ones((3, 2))
    x1, v1 = jax.vmap(lambda x, v, ld: body.solve((x, v), ld, 0.2, PARAMS))(xs, vs, loads)
    e = jax.vmap(lambda x, v: body.energy((x, v), PARAMS))(xs, vs)
    assert x1.shape == v1.shape == (3, 2)
    assert e.shape == (3,)
    for i in range(3):
        xi, vi = body.solve((xs[i], vs[i]), loads[i], 0.2, PARAMS)
        assert_array_roundoff(x1[i], xi, n_ops=body.ops_per_solve(), dtype="float64", label="rigid.vmap.x")
        assert_array_roundoff(v1[i], vi, n_ops=body.ops_per_solve(), dtype="float64", label="rigid.vmap.v")


def test_check_grads():
    """D4 checklist: solve and energy are differentiable in state, load and dt (fwd and rev, order 1)."""
    body = _body()

    def f(x, v, ld, dt):
        x, v, ld, dt = jnp.asarray(x), jnp.asarray(v), jnp.asarray(ld), jnp.asarray(dt)  # why: hook wants jax Arrays
        x1, v1 = body.solve((x, v), ld, dt, PARAMS)
        return jnp.sum(x1**2) + jnp.vdot(v1, ld) + body.energy((x1, v1), PARAMS)

    (x, v), ld = _random(2, 4)
    check_grads(f, (x, v, ld, jnp.asarray(0.3)), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """D4 checklist: repeated solves with the same shapes compile once."""
    body = _body()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(ss, load, dt):
        return body.solve(ss, load, dt, PARAMS)

    for seed in range(3):
        ss, load = _random(2, seed)
        jax.block_until_ready(run(ss, load, jnp.asarray(0.1 * (seed + 1))))

"""Unit tests of cfdlab.fsi.ale1d (contract docs/design/phase-7F.md revision 2, section 3.4).

``ALEAcoustics1D`` is the ALE finite-volume fluid partition of the piston problem: linear acoustics
``p_t + rho c^2 u_x = 0``, ``rho u_t + p_x = 0`` with central fluxes ``G = (A - w I) q_f`` and implicit midpoint
(Farhat, Geuzaine and Grandmont 2001, doi:10.1006/jcph.2001.6932). Checked: hand values, the discrete midpoint
equations against an independent NumPy flux, free-stream preservation on a moving mesh (DGCL), the fixed-mesh
energy identity ``E^{n+1} - E^n = -dt p_b^{n+1/2} w_b``, second-order convergence to a standing wave on fixed and
moving meshes, and the D4 checklist (shape and dtype incl. vmap, jit equals eager, ValueError rules, int config,
check_grads, no retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fsi.ale1d import ALEAcoustics1D, linear_nodes
from cfdlab.fsi.base import AbstractFluidPartition, InterfaceVector, Load
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

PARAMS = None


def _fluid(n_cells=8, length0=1.0, rho=1.2, c=0.8):
    return ALEAcoustics1D(n_cells=n_cells, length0=length0, rho=rho, c=c)


def _random_q(n, seed, dtype=jnp.float64):
    return jax.random.normal(jax.random.key(seed), (n, 2), dtype)


def _random_nodes(n, length, seed, amp, dtype=jnp.float64):
    """Uniform nodes on [0, length] with the interior nodes moved by up to ``amp / n`` (ends fixed)."""
    base = linear_nodes(jnp.asarray(length, dtype), n)
    shift = amp / n * jax.random.uniform(jax.random.key(seed), (n + 1,), dtype, -1.0, 1.0)
    return base + shift.at[0].set(0.0).at[-1].set(0.0)


def _residual_np(fl, q0, q1, nodes0, nodes1, w_b, dt):
    """Independent float64 NumPy residual ``|K|^{n+1} q^{n+1} - |K|^n q^n + dt (G_R - G_L)(q^{n+1/2})``.

    Also returns the magnitude sum of the cancelling terms per cell (the round-off scale).
    """
    q0, q1, x0, x1 = (np.asarray(a, np.float64) for a in (q0, q1, nodes0, nodes1))
    qm = 0.5 * (q0 + q1)
    w = (x1 - x0) / dt
    qf = np.empty((qm.shape[0] + 1, 2))
    qf[0] = (qm[0, 0], 0.0)
    qf[1:-1] = 0.5 * (qm[:-1] + qm[1:])
    qf[-1] = (qm[-1, 0], w_b)
    a = np.array([[0.0, fl.rho * fl.c**2], [1.0 / fl.rho, 0.0]])
    g = qf @ a.T - w[:, None] * qf
    k0, k1 = np.diff(x0)[:, None], np.diff(x1)[:, None]
    res = k1 * q1 - k0 * q0 + dt * (g[1:] - g[:-1])
    gabs = np.abs(qf) @ np.abs(a.T) + np.abs(w[:, None] * qf)
    scale = np.abs(k1 * q1) + np.abs(k0 * q0) + dt * (gabs[1:] + gabs[:-1])
    return res, scale


def _energy_np(fl, q, nodes):
    q, k = np.asarray(q, np.float64), np.diff(np.asarray(nodes, np.float64))
    return float(np.sum(k * (q[:, 0] ** 2 / (2 * fl.rho * fl.c**2) + fl.rho * q[:, 1] ** 2 / 2)))


def test_is_final_fluid_partition():
    """Abstract/final rule: ALEAcoustics1D implements every abstract method of AbstractFluidPartition."""
    assert issubclass(ALEAcoustics1D, AbstractFluidPartition)
    assert not getattr(ALEAcoustics1D, "__abstractmethods__", frozenset())
    assert isinstance(_fluid(), AbstractFluidPartition)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_linear_nodes_hand_value(dtype):
    """Harmonic extension in 1D is the uniform node set ``X_j = j L / n``: L = 2, n = 4 gives 0, 1/2, 1, 3/2, 2."""
    nodes = linear_nodes(jnp.asarray(2.0, dtype), 4)
    assert nodes.shape == (5,)
    assert nodes.dtype == dtype
    assert np.array_equal(np.asarray(nodes), [0.0, 0.5, 1.0, 1.5, 2.0])


def test_solve_nodes_hand_value_fixed():
    """One cell, fixed mesh ``[0, 1]``, rho = c = 1, dt = 1/2, w_b = 1, q^n = (1, 1/4).

    Wall flux ``(0, p_m)``, piston flux ``(w_b, p_m)``: ``p^{n+1} = 1 - 1/2 = 1/2``, ``u^{n+1} = u^n = 1/4`` and
    ``p_b^{n+1/2} = 3/4``; exact binary fractions (the system matrix is the identity).
    """
    fl = ALEAcoustics1D(n_cells=1, length0=1.0, rho=1.0, c=1.0)
    nodes = jnp.asarray([0.0, 1.0])
    q1, pb = fl.solve_nodes(jnp.asarray([[1.0, 0.25]]), nodes, nodes, jnp.asarray(1.0), 0.5, PARAMS)
    assert np.array_equal(np.asarray(q1), [[0.5, 0.25]])
    assert float(pb) == 0.75


def test_solve_nodes_hand_value_moving():
    """One cell stretching ``[0, 1] -> [0, 3/2]`` over dt = 1/2 (w = (0, 1), w_b = 1), rho = c = 1, q^n = (1, 1).

    Piston flux ``(w_b - w p_m, p_m - w w_b) = (1 - p_m, p_m - 1)``, wall flux ``(0, p_m)``. Hence
    ``3/2 p^{n+1} = 1 - (1 - p_m) / 2`` gives ``p^{n+1} = 3/5`` and ``3/2 u^{n+1} = 1 + 1/2`` gives ``u^{n+1} = 1``;
    ``p_b^{n+1/2} = 4/5``.
    """
    fl = ALEAcoustics1D(n_cells=1, length0=1.0, rho=1.0, c=1.0)
    q1, pb = fl.solve_nodes(
        jnp.asarray([[1.0, 1.0]]), jnp.asarray([0.0, 1.0]), jnp.asarray([0.0, 1.5]), jnp.asarray(1.0), 0.5, PARAMS
    )
    assert_array_roundoff(q1, np.asarray([[0.6, 1.0]]), n_ops=fl.ops_per_solve(), dtype="float64", label="ale1d.hand")
    assert_roundoff(float(pb) - 0.8, scale=0.8, n_ops=fl.ops_per_solve(), dtype="float64", label="ale1d.hand.pb")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_midpoint_equations(seed):
    """Discrete law of section 3.4: the ALE midpoint residual vanishes per cell to round-off on a random moving mesh.

    The residual is recomputed in float64 NumPy from an independent flux evaluation (wall ``(p_1, 0)``, central
    interior, piston ``(p_N, w_b)``), scale the summed magnitudes of the terms per cell.
    """
    n, dt = 12, 0.05
    fl = _fluid(n_cells=n)
    q0 = _random_q(n, seed)
    nodes0 = _random_nodes(n, 1.0, seed + 10, 0.3)
    nodes1 = _random_nodes(n, 1.1, seed + 20, 0.3)
    w_b = (nodes1[-1] - nodes0[-1]) / dt
    q1, pb = fl.solve_nodes(q0, nodes0, nodes1, w_b, dt, PARAMS)
    res, scale = _residual_np(fl, q0, q1, nodes0, nodes1, float(w_b), dt)
    assert_roundoff(
        float(np.max(np.abs(res) / np.max(scale))),
        scale=1.0,
        n_ops=fl.ops_per_solve(),
        dtype="float64",
        label=f"ale1d.midpoint_residual[{seed}]",
    )
    assert_roundoff(
        float(pb) - 0.5 * float(q0[-1, 0] + q1[-1, 0]),
        scale=float(abs(q0[-1, 0]) + abs(q1[-1, 0])),
        n_ops=2,
        dtype="float64",
        label=f"ale1d.p_b[{seed}]",
    )


def test_free_stream_moving_mesh():
    """DGCL (Thomas and Lombard 1979, doi:10.2514/3.61273): a uniform state is preserved on a moving mesh.

    The state ``(1.3, 0)`` is kept on a mesh whose interior nodes move randomly (ends fixed, ``w_b = 0``),
    10 steps; scale 1.3, ``n_ops`` 10 steps of ``ops_per_solve``.
    """
    n, dt = 16, 0.01
    fl = _fluid(n_cells=n)
    q_bar = jnp.broadcast_to(jnp.asarray([1.3, 0.0]), (n, 2))
    q, nodes = q_bar, linear_nodes(jnp.asarray(1.0), n)
    step = eqx.filter_jit(lambda q, a, b, w, h: fl.solve_nodes(q, a, b, w, h, PARAMS))
    for k in range(10):
        nodes1 = _random_nodes(n, 1.0, 100 + k, 0.3)
        q, _ = step(q, nodes, nodes1, jnp.asarray(0.0), jnp.asarray(dt))
        nodes = nodes1
    assert_roundoff(
        float(jnp.max(jnp.abs(q - q_bar))),
        scale=1.3,
        n_ops=10 * fl.ops_per_solve(),
        dtype="float64",
        label="ale1d.free_stream",
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fixed_mesh_energy_identity(seed):
    """Section 3.4: on a fixed mesh, ``E_f^{n+1} - E_f^n = -dt p_b^{n+1/2} w_b`` to round-off.

    The identity is exact in exact arithmetic (``H A`` symmetric, telescoping central fluxes), here with a
    nonzero piston-face velocity ``w_b``; scale ``E_f^n + E_f^{n+1} + dt |p_b w_b|``, ``n_ops = 12 n`` plus the solve.
    """
    n, dt, w_b = 16, 0.07, 0.6
    fl = _fluid(n_cells=n)
    q0 = _random_q(n, seed)
    nodes = _random_nodes(n, 1.0, seed + 30, 0.3)
    q1, pb = fl.solve_nodes(q0, nodes, nodes, jnp.asarray(w_b), dt, PARAMS)
    e0, e1 = _energy_np(fl, q0, nodes), _energy_np(fl, q1, nodes)
    work = dt * float(pb) * w_b
    assert_roundoff(
        e1 - e0 + work,
        scale=e0 + e1 + abs(work),
        n_ops=12 * n + fl.ops_per_solve(),
        dtype="float64",
        label=f"ale1d.energy_identity[{seed}]",
    )


def test_solve_is_solve_nodes_on_linear_nodes():
    """Section 3.4: ``solve`` is ``solve_nodes`` on the linear node sets of ``L_0 + x0`` and ``L_0 + x1``.

    The nodes are ``linear_nodes(L_0 + x0)``, ``linear_nodes(L_0 + x1)`` with ``w_b = (x1 - x0) / dt``;
    the load is ``L^{n+1/2} = p_b^{n+1/2}`` of shape (1,) (bitwise equal).
    """
    fl, dt = _fluid(n_cells=10, length0=1.5), 0.04
    q0 = _random_q(10, 5)
    x0, x1 = jnp.asarray([0.01]), jnp.asarray([0.03])

    def both(q0, x0, x1):
        q1, load = fl.solve(q0, x0, x1, dt, PARAMS)
        w_b = (x1[0] - x0[0]) / dt
        q1n, pb = fl.solve_nodes(q0, linear_nodes(1.5 + x0[0], 10), linear_nodes(1.5 + x1[0], 10), w_b, dt, PARAMS)
        return q1, load, q1n, pb

    q1, load, q1n, pb = eqx.filter_jit(both)(q0, x0, x1)
    l_typed: Load = load
    assert l_typed.shape == (1,)
    assert bool(jnp.array_equal(q1, q1n))
    assert bool(jnp.array_equal(load[0], pb))


def test_interface_work_hand_value():
    """Section 3.4: ``interface_work = dt p_b^{n+1/2} w_b = p_b^{n+1/2} (x1 - x0)`` from the fluid states.

    Piston-cell pressures 1 and 2 give ``p_b^{n+1/2} = 3/2``; ``x1 - x0 = 1/4`` gives ``W = 3/8``.
    """
    fl = _fluid(n_cells=3)
    fs = jnp.asarray([[0.0, 5.0], [7.0, 1.0], [1.0, -3.0]])
    fs1 = jnp.asarray([[4.0, 2.0], [3.0, 1.0], [2.0, 9.0]])
    x0, x1 = jnp.asarray([0.25]), jnp.asarray([0.5])
    assert float(fl.interface_work(fs, fs1, x0, x1, 0.5, PARAMS)) == 0.375
    assert isinstance(fl.ops_per_solve(), int)
    assert fl.ops_per_solve() > 0


def _standing_wave_avg(fl, nodes, t):
    """Exact cell averages of the standing wave on the cells of ``nodes``.

    ``p = cos(k x) cos(k c t)``, ``u = sin(k x) sin(k c t) / (rho c)``, ``k = pi / L_0``
    (walls at 0 and ``L_0``).
    """
    k = np.pi / fl.length0
    x = np.asarray(nodes, np.float64)
    h = np.diff(x)
    p = (np.sin(k * x[1:]) - np.sin(k * x[:-1])) / (k * h) * np.cos(k * fl.c * t)
    u = -(np.cos(k * x[1:]) - np.cos(k * x[:-1])) / (k * h) * np.sin(k * fl.c * t) / (fl.rho * fl.c)
    return np.stack([p, u], axis=1)


def _moving_nodes(fl, n, t, amp):
    """Smooth interior mesh motion ``x = xi + amp L_0 sin(pi xi / L_0) sin(2 pi t)``, ends fixed."""
    xi = linear_nodes(jnp.asarray(fl.length0), n)
    return xi + amp * fl.length0 * jnp.sin(jnp.pi * xi / fl.length0) * jnp.sin(2 * jnp.pi * t)


@pytest.mark.slow  # 91.8 s (fixed) and 23.5 s (moving) measured on the loaded machine
@pytest.mark.parametrize("amp", [0.0, 0.05], ids=["fixed", "moving"])
def test_second_order_standing_wave(amp):
    """Design order 2 in space and time: closed tube (``w_b = 0``), exact standing wave, ``T = 1``, CFL 0.5.

    Error ``max |q - q_exact|`` over cell averages at ``n = 8, 16, 32, 64``; ``amp = 0.05`` moves the interior
    nodes smoothly (the ALE terms are exercised, ends fixed).
    """
    hs, errs = [], []
    for n in (8, 16, 32, 64):
        fl = ALEAcoustics1D(n_cells=n, length0=1.0, rho=1.0, c=1.0)
        steps = 2 * n
        dt = 1.0 / steps
        q0 = jnp.asarray(_standing_wave_avg(fl, _moving_nodes(fl, n, 0.0, amp), 0.0))

        def body(i, q, fl=fl, n=n, dt=dt):
            t0 = i * dt
            n0, n1 = _moving_nodes(fl, n, t0, amp), _moving_nodes(fl, n, t0 + dt, amp)
            return fl.solve_nodes(q, n0, n1, jnp.asarray(0.0), dt, PARAMS)[0]

        q = eqx.filter_jit(lambda q, body=body, steps=steps: jax.lax.fori_loop(0, steps, body, q))(q0)
        exact = _standing_wave_avg(fl, _moving_nodes(fl, n, 1.0, amp), 1.0)
        hs.append(1.0 / n)
        errs.append(float(np.max(np.abs(np.asarray(q) - exact))))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=1.0, label=f"ale1d.standing_wave[{amp}]")


INVALID = {
    "n_cells_positive": (lambda: _fluid(n_cells=0), "n_cells"),
    "length0_positive": (lambda: _fluid(length0=0.0), "length0"),
    "rho_positive": (lambda: _fluid(rho=-1.0), "rho"),
    "c_positive": (lambda: _fluid(c=0.0), "c"),
    "linear_nodes_n_cells": (lambda: linear_nodes(jnp.asarray(1.0), 0), "n_cells"),
    "state_shape": (
        lambda: _fluid(n_cells=4).solve(jnp.zeros((3, 2)), jnp.zeros(1), jnp.zeros(1), 0.1, PARAMS),
        "n_cells",
    ),
    "interface_shape": (
        lambda: _fluid(n_cells=4).solve(jnp.zeros((4, 2)), jnp.zeros(2), jnp.zeros(2), 0.1, PARAMS),
        "interface",
    ),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range and static-shape rules of section 3.4 (n >= 1, L_0, rho, c > 0, shapes (n, 2), (1,))."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_int_config_accepted():
    """Int static config is coerced to float and an int ``dt`` (ScalarLike) gives the float result bitwise."""
    fl = ALEAcoustics1D(n_cells=4, length0=1, rho=2, c=3)
    assert isinstance(fl.length0, float)
    assert isinstance(fl.rho, float)
    assert isinstance(fl.c, float)
    q0, x0, x1 = _random_q(4, 6), jnp.asarray([0.0]), jnp.asarray([0.1])
    a = eqx.filter_jit(lambda q: fl.solve(q, x0, x1, 1, PARAMS))(q0)
    b = eqx.filter_jit(lambda q: fl.solve(q, x0, x1, 1.0, PARAMS))(q0)
    assert all(bool(jnp.array_equal(p, q)) for p, q in zip(a, b, strict=True))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_jit_eager_dtype(dtype):
    """D4 checklist: jit equals eager and the dtype is preserved (float32 stays float32) for every method."""
    fl = _fluid()
    q0 = _random_q(8, 7, dtype)
    x0, x1 = jnp.asarray([0.0], dtype), jnp.asarray([0.02], dtype)

    def run(f, q, a, b):
        q1, ld = f.solve(q, a, b, 0.05, PARAMS)
        return q1, ld, f.interface_work(q, q1, a, b, 0.05, PARAMS), linear_nodes(f.length0 + b[0], f.n_cells)

    eager = run(fl, q0, x0, x1)
    jitted = eqx.filter_jit(run)(fl, q0, x0, x1)
    for p, q in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert p.dtype == q.dtype == dtype
        assert_array_roundoff(p, q, n_ops=fl.ops_per_solve(), dtype=np.dtype(dtype).name, label="ale1d.jit_eager")
    x: InterfaceVector = x1
    assert jitted[0].shape == (8, 2)
    assert jitted[1].shape == x.shape == (1,)


def test_vmap_batch():
    """D4 checklist: vmap over a batch of states and interface positions equals the per-sample solve."""
    fl = _fluid()
    qs = jax.random.normal(jax.random.key(8), (3, 8, 2))
    x1s = jnp.asarray([[0.01], [0.02], [-0.03]])
    x0 = jnp.asarray([0.0])
    q1, ld = jax.vmap(lambda q, b: fl.solve(q, x0, b, 0.05, PARAMS))(qs, x1s)
    assert q1.shape == (3, 8, 2)
    assert ld.shape == (3, 1)
    one = eqx.filter_jit(lambda q, b: fl.solve(q, x0, b, 0.05, PARAMS))
    for i in range(3):
        qi, li = one(qs[i], x1s[i])
        assert_array_roundoff(q1[i], qi, n_ops=fl.ops_per_solve(), dtype="float64", label="ale1d.vmap.q")
        assert_array_roundoff(ld[i], li, n_ops=fl.ops_per_solve(), dtype="float64", label="ale1d.vmap.load")


@pytest.mark.slow  # 31.5 s measured twice on the loaded machine
def test_check_grads():
    """D4 checklist: solve is differentiable in the state, the interface position and dt (fwd and rev, order 1)."""
    fl = _fluid(n_cells=6)

    def f(q, x1, dt):
        q, x1, dt = jnp.asarray(q), jnp.asarray(x1), jnp.asarray(dt)  # why: hook wants jax Arrays
        q1, ld = fl.solve(q, jnp.zeros_like(x1), x1, dt, PARAMS)
        return jnp.sum(q1**2) + jnp.sum(ld * x1) + fl.interface_work(q, q1, jnp.zeros_like(x1), x1, dt, PARAMS)

    check_grads(jax.jit(f), (_random_q(6, 9), jnp.asarray([0.02]), jnp.asarray(0.05)), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """D4 checklist: repeated solves with the same shapes compile once."""
    fl = _fluid()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(q, x0, x1, dt):
        return fl.solve(q, x0, x1, dt, PARAMS)

    for seed in range(3):
        jax.block_until_ready(
            run(_random_q(8, seed), jnp.asarray([0.0]), jnp.asarray([0.01 * seed]), jnp.asarray(0.05))
        )

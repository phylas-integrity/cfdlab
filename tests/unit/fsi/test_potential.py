"""Unit tests of cfdlab.fsi.potential (contract docs/design/phase-7F.md revision 2, section 3.7).

``PotentialChannel`` is the inviscid incompressible fluid at rest in ``[0, L] x [0, H]`` with an elastic wall at
``y = H``: ``-lap p = 0``, ``p = 0`` at ``x = 0, L``, ``dp/dn = 0`` on ``y = 0`` and ``dp/dy = -rho_f a`` on the
wall (Causin, Gerbeau and Nobile 2005, doi:10.1016/j.cma.2004.12.005). Checked: a hand-computed added-mass
operator on a 2 x 1 Q1 mesh, the load law ``L = -rho_f M_A a``, the midpoint kinematics of the wall velocity,
symmetry and positivity of ``M_A``, second-order convergence of ``lambda_max(M_A)`` to the separation-of-variables
value ``(L / pi) coth(pi H / L)``, the discrete added-mass energy identity, ``interface_work``, and the D4 checklist
(shape and dtype incl. vmap, jit equals eager, ValueError rules, int config, check_grads, no retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.base import AbstractFluidPartition, InterfaceVector, Load
from cfdlab.fsi.potential import PotentialChannel
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.meshes.simplex import structured_simplex_mesh
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
)

pytestmark = pytest.mark.unit

PARAMS = None
SOLVER = DenseLU(throw=False)


def _space(nx=8, ny=2, length=1.0, height=0.25, degree=1):
    return FunctionSpace(structured_quad_mesh((nx, ny), (0.0, 0.0), (length, height)), degree)


def _channel(nx=8, ny=2, rho_f=1.3, length=1.0, height=0.25):
    return PotentialChannel(space=_space(nx, ny, length, height), rho_f=rho_f, solver=SOLVER)


def _random(n_if, seed, dtype=jnp.float64):
    kv, kx0, kx1 = jax.random.split(jax.random.key(seed), 3)
    v0 = jax.random.normal(kv, (n_if,), dtype)
    x0 = jax.random.normal(kx0, (n_if,), dtype)
    x1 = x0 + 0.1 * jax.random.normal(kx1, (n_if,), dtype)
    return v0, x0, x1


def _n_if(ch):
    return int(ch.added_mass_operator().shape[0])


def test_is_final_fluid_partition():
    """Abstract/final rule: the channel implements every abstract method of AbstractFluidPartition."""
    assert issubclass(PotentialChannel, AbstractFluidPartition)
    assert not getattr(PotentialChannel, "__abstractmethods__", frozenset())
    assert isinstance(_channel(), AbstractFluidPartition)


@pytest.mark.slow  # measured 23.2 s (loaded laptop, 2026-11-28; idle re-time at step 23)
def test_hand_value_two_cells():
    """Q1 Galerkin Laplacian by hand on ``[0, 2] x [0, 1]`` with 2 x 1 unit squares.

    The unit-square Q1 stiffness has diagonal 2/3, edge neighbour -1/6 and opposite corner -1/3. Free dofs are
    the bottom and top nodes at ``x = 1`` (both shared by the two cells along the edge ``x = 1``):
    ``K_FF = [[4/3, -1/3], [-1/3, 4/3]]``. The lumped wall mass at ``(1, 1)`` is ``(2 - 0) / 2 = 1``, so
    ``K_FF p = (0, -rho_f a)`` gives ``p_top = -(4/3) / (5/3) rho_f a = -(4/5) rho_f a`` and ``M_A = 4/5``.
    With ``rho_f = 2``, ``dt = 1``, ``v^n = 0``, ``x^n = 0``, ``x^{n+1} = 1/2``: ``v^{n+1} = 1``, ``a = 1``,
    ``L = -8/5`` and ``interface_work = L (x^{n+1} - x^n) = -4/5``.
    """
    ch = PotentialChannel(space=_space(2, 1, 2.0, 1.0), rho_f=2.0, solver=SOLVER)
    ma = ch.added_mass_operator()
    assert ma.shape == (1, 1)
    assert_roundoff(float(ma[0, 0]) - 0.8, scale=0.8, n_ops=ch.ops_per_solve(), dtype="float64", label="pot.hand.MA")
    v0, x0, x1 = jnp.asarray([0.0]), jnp.asarray([0.0]), jnp.asarray([0.5])
    v1, load = ch.solve(v0, x0, x1, 1.0, PARAMS)
    assert float(v1[0]) == 1.0
    assert_roundoff(float(load[0]) + 1.6, scale=1.6, n_ops=ch.ops_per_solve(), dtype="float64", label="pot.hand.L")
    w = ch.interface_work(v0, v1, x0, x1, 1.0, PARAMS)
    assert_roundoff(float(w) + 0.8, scale=0.8, n_ops=ch.ops_per_solve() + 2, dtype="float64", label="pot.hand.W")


@pytest.mark.slow  # measured 10.5 s (loaded laptop, 2026-11-28; idle re-time at step 23)
def test_interface_size_and_ops():
    """Section 3.7 layout: the wall nodes strictly inside ``0 < x < L`` (``nx - 1`` of them) are the interface."""
    ch = _channel(32, 8)
    assert ch.added_mass_operator().shape == (31, 31)
    assert isinstance(ch.ops_per_solve(), int)
    assert ch.ops_per_solve() > 0


@pytest.mark.slow  # measured 29.9 s (loaded laptop, 2026-11-28; idle re-time at step 23)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_load_is_added_mass_times_acceleration(seed):
    """Section 3.7 load law: ``L^{n+1/2} = -rho_f M_A a^{n+1/2}``, ``a = (v^{n+1} - v^n) / dt``, to round-off.

    Scale ``rho_f |M_A| |a|`` (summed magnitudes of the matrix-vector product), ``n_ops`` one fluid solve plus
    the ``n_if`` products of the row.
    """
    ch, dt = _channel(16, 4), 0.05
    v0, x0, x1 = _random(_n_if(ch), seed)
    v1, load = ch.solve(v0, x0, x1, dt, PARAMS)
    ma = ch.added_mass_operator()
    a = (v1 - v0) / dt
    ref = -ch.rho_f * (ma @ a)
    scale = ch.rho_f * float(jnp.max(jnp.abs(ma) @ jnp.abs(a)))
    assert_roundoff(
        float(jnp.max(jnp.abs(load - ref))),
        scale=scale,
        n_ops=ch.ops_per_solve() + 2 * _n_if(ch),
        dtype="float64",
        label=f"pot.load_law[{seed}]",
    )


@pytest.mark.slow  # measured 23.6 s (loaded laptop, 2026-11-28; idle re-time at step 23)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_midpoint_wall_kinematics(seed):
    """Section 3.7: ``v^{n+1} = 2 (x^{n+1} - x^n) / dt - v^n``, i.e. ``(x^{n+1} - x^n) / dt = v^{n+1/2}``."""
    ch, dt = _channel(), 0.05
    v0, x0, x1 = _random(_n_if(ch), seed)
    v1, _ = ch.solve(v0, x0, x1, dt, PARAMS)
    defect = (x1 - x0) / dt - 0.5 * (v0 + v1)
    scale = float(jnp.max(jnp.abs(x1 - x0) / dt + jnp.abs(v0) + jnp.abs(v1)))
    assert_roundoff(float(jnp.max(jnp.abs(defect))), scale=scale, n_ops=8, dtype="float64", label=f"pot.kin[{seed}]")


def test_added_mass_operator_symmetric_positive_definite():
    """Section 3.7: ``M_A`` is SPD on a uniform wall (``h K_FF^{-1}`` restricted to the wall nodes).

    Symmetry defect at round-off (scale ``max |M_A|``, ``n_ops`` one dense solve), every eigenvalue positive.
    """
    ma = np.asarray(_channel(32, 8).added_mass_operator())
    assert_roundoff(
        float(np.max(np.abs(ma - ma.T))),
        scale=float(np.max(np.abs(ma))),
        n_ops=_channel(32, 8).ops_per_solve(),
        dtype="float64",
        label="pot.MA.symmetric",
    )
    lam = np.linalg.eigvalsh(0.5 * (ma + ma.T))
    assert_positive(lam, scale=float(lam.max()), label="pot.MA.positive")


@pytest.mark.slow  # measured 14.9 s (loaded laptop, 2026-11-28; idle re-time at step 23)
def test_first_mode_converges_to_separation_of_variables():
    """Separation of variables (contract section 3.12): ``lambda_max(M_A) -> (L / pi) coth(pi H / L)``.

    ``p = A cosh(pi y / L) sin(pi x / L)`` is harmonic, has ``dp/dy = 0`` at ``y = 0`` and ``p = 0`` at
    ``x = 0, L``; ``dp/dy(H) = -rho_f a`` for ``a = sin(pi x / L)`` gives
    ``p(x, H) = -rho_f (L / pi) coth(pi H / L) a``, so ``lambda_max(M_A) -> (L / pi) coth(pi H / L)``
    (0.48538 for ``L = 1``, ``H = 1/4``). Q1 and the lumped wall mass are second order: order 2 over
    ``8 x 2 .. 64 x 16``.
    """
    length, height = 1.0, 0.25
    exact = length / np.pi / np.tanh(np.pi * height / length)
    hs, errs = [], []
    for nx in (8, 16, 32, 64):
        lam = np.linalg.eigvalsh(np.asarray(_channel(nx, nx // 4, length=length, height=height).added_mass_operator()))
        hs.append(length / nx)
        errs.append(abs(float(lam[-1]) - exact))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=exact, label="pot.first_mode")


@pytest.mark.slow  # measured 12.9 s (loaded laptop, 2026-11-28; idle re-time at step 23)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_added_mass_energy_identity(seed):
    """Discrete added-mass energy law: ``E_f^{n+1} - E_f^n = -interface_work`` to round-off.

    With ``E_f = rho_f v^T M_A v / 2`` and ``M_A`` symmetric, ``E_f^{n+1} - E_f^n = -L^{n+1/2} . (x^{n+1} - x^n)``
    (the fluid at rest stores the kinetic energy of the wall motion; the work it does on the wall is drawn from it).

    Scale: the summed magnitudes of the three terms; ``n_ops`` one solve plus the two quadratic forms.
    """
    ch, dt = _channel(16, 4), 0.05
    v0, x0, x1 = _random(15, seed)
    v1, _ = ch.solve(v0, x0, x1, dt, PARAMS)
    ma = ch.added_mass_operator()
    e0, e1 = ch.rho_f * (v0 @ ma @ v0) / 2, ch.rho_f * (v1 @ ma @ v1) / 2
    w = ch.interface_work(v0, v1, x0, x1, dt, PARAMS)
    assert_roundoff(
        float(e1 - e0 + w),
        scale=float(jnp.abs(e1) + jnp.abs(e0) + jnp.abs(w)),
        n_ops=ch.ops_per_solve() + 4 * 15 * 15,
        dtype="float64",
        label=f"pot.energy[{seed}]",
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_interface_work_is_load_dot_displacement(seed):
    """Section 3.7: ``interface_work = L^{n+1/2} . (x^{n+1} - x^n)``, recomputed from the fluid states alone."""
    ch, dt = _channel(), 0.05
    v0, x0, x1 = _random(7, seed)
    v1, load = ch.solve(v0, x0, x1, dt, PARAMS)
    w = ch.interface_work(v0, v1, x0, x1, dt, PARAMS)
    ref = jnp.vdot(load, x1 - x0)
    assert_roundoff(
        float(w - ref),
        scale=float(jnp.vdot(jnp.abs(load), jnp.abs(x1 - x0))),
        n_ops=ch.ops_per_solve() + 2 * 7,
        dtype="float64",
        label=f"pot.work[{seed}]",
    )


INVALID = {
    "rho_f_positive": (lambda: _channel(rho_f=0.0), "rho_f"),
    "degree_1": (lambda: PotentialChannel(space=_space(degree=2), rho_f=1.0, solver=SOLVER), "degree"),
    "scalar_space": (
        lambda: PotentialChannel(
            space=FunctionSpace(structured_quad_mesh((4, 2), (0.0, 0.0), (1.0, 0.5)), 1, components=2),
            rho_f=1.0,
            solver=SOLVER,
        ),
        "components",
    ),
    "quadrilateral": (
        lambda: PotentialChannel(
            space=FunctionSpace(structured_simplex_mesh((4, 2), (0.0, 0.0), (1.0, 0.5)), 1), rho_f=1.0, solver=SOLVER
        ),
        "quadrilateral",
    ),
    "wall_nodes": (lambda: _channel(nx=1, ny=1), "wall"),
    "state_shape": (lambda: _channel().solve(jnp.zeros(3), jnp.zeros(7), jnp.zeros(7), 0.1, PARAMS), "n_if"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.7 (rho_f > 0, scalar Q1 on quadrilaterals, a wall node, state length) raise."""
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


def test_int_config_accepted():
    """Int ``rho_f`` is coerced to float and an int ``dt`` (ScalarLike) gives the float result bitwise."""
    ch = PotentialChannel(space=_space(), rho_f=2, solver=SOLVER)
    assert isinstance(ch.rho_f, float)
    v0, x0, x1 = _random(7, 5)
    a = ch.solve(v0, x0, x1, 1, PARAMS)
    b = ch.solve(v0, x0, x1, 1.0, PARAMS)
    assert all(bool(jnp.array_equal(p, q)) for p, q in zip(a, b, strict=True))


@pytest.mark.slow  # measured 24.6 s (loaded laptop, 2026-11-28; idle re-time at step 23)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_jit_eager_dtype(dtype):
    """D4 checklist: jit equals eager and the dtype is preserved (float32 stays float32) for every method."""
    ch, dt = _channel(), 0.05
    v0, x0, x1 = _random(7, 3, dtype)

    def run(c, v, a, b):
        v1, load = c.solve(v, a, b, dt, PARAMS)
        return v1, load, c.interface_work(v, v1, a, b, dt, PARAMS)

    eager = run(ch, v0, x0, x1)
    jitted = eqx.filter_jit(run)(ch, v0, x0, x1)
    name = np.dtype(dtype).name
    for p, q in zip(eager, jitted, strict=True):
        assert p.dtype == q.dtype == dtype
        assert_array_roundoff(p, q, n_ops=ch.ops_per_solve(), dtype=name, label=f"pot.jit_eager[{name}]")
    load: Load = jitted[1]
    assert load.shape == (7,)


@pytest.mark.slow  # measured 12.2 s (loaded laptop, 2026-11-28; idle re-time at step 23)
def test_vmap_batch():
    """D4 checklist: vmap over a batch of wall states equals the per-sample solve, shapes ``(batch, n_if)``."""
    ch, dt = _channel(), 0.05
    v0s, x0s, x1s = (jnp.stack(c) for c in zip(*(_random(7, s) for s in range(3)), strict=True))
    v1s, loads = jax.vmap(lambda v, a, b: ch.solve(v, a, b, dt, PARAMS))(v0s, x0s, x1s)
    ws = jax.vmap(lambda v, w, a, b: ch.interface_work(v, w, a, b, dt, PARAMS))(v0s, v1s, x0s, x1s)
    assert v1s.shape == loads.shape == (3, 7)
    assert ws.shape == (3,)
    for i in range(3):
        v1, load = ch.solve(v0s[i], x0s[i], x1s[i], dt, PARAMS)
        assert_array_roundoff(v1s[i], v1, n_ops=ch.ops_per_solve(), dtype="float64", label="pot.vmap.v")
        assert_array_roundoff(loads[i], load, n_ops=ch.ops_per_solve(), dtype="float64", label="pot.vmap.L")


@pytest.mark.slow  # measured 66.4 s (loaded laptop, 2026-11-28; idle re-time at step 23)
def test_check_grads():
    """D4 checklist: solve and interface_work are differentiable in the wall state, the iterate and dt."""
    ch = _channel(4, 2)

    def f(v0, x0, x1, dt):
        v0, x0, x1, dt = jnp.asarray(v0), jnp.asarray(x0), jnp.asarray(x1), jnp.asarray(dt)  # why: hook wants Arrays
        v1, load = ch.solve(v0, x0, x1, dt, PARAMS)
        return jnp.vdot(load, v1) + ch.interface_work(v0, v1, x0, x1, dt, PARAMS)

    v0, x0, x1 = _random(3, 4)
    check_grads(f, (v0, x0, x1, jnp.asarray(0.3)), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """D4 checklist: repeated solves with the same shapes compile once."""
    ch = _channel()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(v0, x0, x1, dt):
        return ch.solve(v0, x0, x1, dt, PARAMS)

    for seed in range(3):
        v0, x0, x1 = _random(7, seed)
        jax.block_until_ready(run(v0, x0, x1, jnp.asarray(0.05 * (seed + 1))))


def test_interface_vector_alias():
    """Section 3 convention: the wall velocity, iterate and load share the ``InterfaceVector`` layout."""
    ch = _channel()
    x: InterfaceVector = jnp.zeros(7)
    v1, load = ch.solve(x, x, x, 0.1, PARAMS)
    assert v1.shape == load.shape == x.shape
    assert not bool(jnp.any(load))

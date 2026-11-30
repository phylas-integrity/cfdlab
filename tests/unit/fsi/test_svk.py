"""Unit tests of cfdlab.fsi.svk (contract docs/design/phase-7F.md revision 2, section 3.11).

``SaintVenantKirchhoff2D`` is the total-Lagrangian St. Venant-Kirchhoff plane-strain Q2 structure partition
(Holzapfel 2000; Turek and Hron 2006, doi:10.1007/3-540-34596-5_15). Checked: hand values of the accessors and of
the stored energy ``W = lambda tr(E)^2 / 2 + mu E : E``; the exact homogeneous uniaxial-stretch solution of the
nonlinear static problem; static equilibrium as the stationarity of the total potential; frame indifference
(a rigid rotation stores no energy); the two discrete midpoint equations of the dynamics; the exact kinetic/elastic
energy split of the midpoint step and its ``O(dt^3)`` per-step energy defect; Q2 point evaluation of
``tip_displacement``; and the D4 checklist (shape and dtype incl. vmap, jit equals eager, ValueError rules, int
config, check_grads through the implicit adjoint of the Newton solve, no retracing).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.fem.space import FunctionSpace
from cfdlab.fsi.base import AbstractStructurePartition, InterfaceVector, Load
from cfdlab.fsi.svk import SaintVenantKirchhoff2D
from cfdlab.linalg.dense import DenseLU
from cfdlab.meshes.quad import structured_quad_mesh
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff

pytestmark = pytest.mark.unit

PARAMS = None
RHO, MU, LAM = 2.0, 1.0, 2.0
LX, LY = 2.0, 1.0
# Newton solver settings (solver configuration, not assertion tolerances): tight enough that the last
# iterate is at round-off after quadratic convergence.
NEWTON_RTOL = 1e-13
NEWTON_ATOL = 1e-13
NEWTON_STEPS = 40
# Per-entry residual operation count: a node touches at most 4 cells, 16 Gauss points each, about 30
# operations per point for F, E, S, P and the test-gradient contraction.
N_OPS_RES = 4 * 16 * 30


def _newton():
    return NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=NEWTON_STEPS,
        linear_solver=DenseLU(throw=False),
        adjoint_solver=DenseLU(throw=False),
        throw=False,
    )


def _space(nx=2, ny=1, degree=2, components=2):
    return FunctionSpace(structured_quad_mesh((nx, ny), (0.0, 0.0), (LX, LY)), degree, components=components)


def _edge(space, axis, value):
    c = np.asarray(space.nodes)
    return np.flatnonzero(np.isclose(c[:, axis], value)).astype(np.int32)


def _cantilever(space=None, rho_s=RHO, mu=MU, lam=LAM):
    """Left edge clamped in both components, right edge wetted."""
    space = _space() if space is None else space
    left = _edge(space, 0, 0.0)
    clamped = np.sort(np.concatenate([2 * left, 2 * left + 1])).astype(np.int32)
    return SaintVenantKirchhoff2D(
        space=space,
        rho_s=rho_s,
        lame_mu=mu,
        lame_lambda=lam,
        clamped_dofs=jnp.asarray(clamped),
        wet_nodes=jnp.asarray(_edge(space, 0, LX)),
        newton=_newton(),
    )


def _random_state(svk, seed, amp=0.1, dtype=jnp.float64):
    n = svk.space.dofmap.n_dofs
    ku, kv, kl = jax.random.split(jax.random.key(seed), 3)
    free = 1.0 - _clamped_mask(svk)
    u = amp * jax.random.normal(ku, (n, 2), dtype) * free.astype(dtype)
    v = amp * jax.random.normal(kv, (n, 2), dtype) * free.astype(dtype)
    load: Load = amp * jax.random.normal(kl, (2 * svk.wet_nodes.shape[0],), dtype)
    return (u, v), load


def _clamped_mask(svk):
    n = svk.space.dofmap.n_dofs
    m = np.zeros(2 * n)
    m[np.asarray(svk.clamped_dofs)] = 1.0
    return jnp.asarray(m.reshape(n, 2))


def _elastic(svk, u):
    return svk.energy((u, jnp.zeros_like(u)), PARAMS)


def _kinetic_grad(svk, v):
    """``M v`` as the gradient of the kinetic energy ``v^T M v / 2``."""
    return jax.grad(lambda w: svk.energy((jnp.zeros_like(w), w), PARAMS))(v)


def _external(svk, load, b):
    """Nodal external force: consistent body force ``rho_s b_i int phi_a`` plus the wet nodal load."""
    m = svk.space.measure("dof")
    f = svk.rho_s * m[:, None] * jnp.asarray(b, dtype=m.dtype)[None, :]
    return f.at[svk.wet_nodes].add(load.reshape(-1, 2))


def test_is_final_structure_partition():
    """Abstract/final rule: the SVK partition implements every abstract method of AbstractStructurePartition."""
    assert issubclass(SaintVenantKirchhoff2D, AbstractStructurePartition)
    assert not getattr(SaintVenantKirchhoff2D, "__abstractmethods__", frozenset())
    assert isinstance(_cantilever(), AbstractStructurePartition)


def test_accessors_hand_value():
    """Section 3.1 accessors: ``x = u`` at the wet nodes (interleaved), the predictor ``x + dt v``, and the energy.

    On ``[0, 2] x [0, 1]`` (area 2) with ``u = (x, 0)``, ``v = (1, 0)``, ``rho_s = 2``, ``mu = 1``, ``lambda = 2``:
    ``F = diag(2, 1)``, ``E = diag(3/2, 0)``, ``W = lambda (3/2)^2 / 2 + mu (3/2)^2 = 9/2`` per unit area, so the
    elastic energy is 9; the kinetic energy ``rho_s |v|^2 area / 2`` is 2 (Q2 interpolates both exactly).
    """
    svk = _cantilever()
    c = svk.space.nodes
    u = jnp.stack([c[:, 0], jnp.zeros_like(c[:, 0])], axis=-1)
    v = jnp.stack([jnp.ones_like(c[:, 0]), jnp.zeros_like(c[:, 0])], axis=-1)
    wet = np.asarray(svk.wet_nodes)
    x = svk.interface_displacement((u, v))
    assert x.shape == (2 * wet.size,)
    assert np.array_equal(np.asarray(x), np.stack([np.asarray(c)[wet, 0], np.zeros(wet.size)], -1).reshape(-1))
    xp = svk.predict((u, v), 0.5)
    assert np.array_equal(np.asarray(xp), np.asarray(x) + 0.5 * np.tile([1.0, 0.0], wet.size))
    e = svk.energy((u, v), PARAMS)
    assert_roundoff(float(e) - 11.0, scale=11.0, n_ops=N_OPS_RES, dtype="float64", label="svk.energy_hand")
    assert isinstance(svk.ops_per_solve(), int)
    assert svk.ops_per_solve() > 0


@pytest.mark.parametrize(
    "theta", [pytest.param(0.3, marks=pytest.mark.slow), 1.1, 2.5]
)  # 0.3 measured 46.4 s (loaded laptop, 2026-11-28)
def test_rigid_rotation_stores_no_energy(theta):
    """Frame indifference of SVK: ``u = (R - I) X`` gives ``F = R``, ``E = 0``, so ``W = 0`` and ``R_int = 0``.

    Scales: the energy terms cancel at the size ``(lambda + 2 mu) |grad u|^2 area``; the internal force (gradient
    of the elastic energy) at ``(lambda + 2 mu) (2 g + g^2) (1 + g) max_a int |grad phi_a|``, ``g = max|R - I|``.
    """
    svk = _cantilever()
    c = svk.space.nodes
    r = jnp.asarray([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    u = c @ (r - jnp.eye(2)).T
    gnorm = float(jnp.max(jnp.abs(r - jnp.eye(2))))
    w = _elastic(svk, u)
    big = (LAM + 2 * MU) * (2 * gnorm + gnorm**2) ** 2 * LX * LY
    assert_roundoff(float(w), scale=big, n_ops=N_OPS_RES, dtype="float64", label=f"svk.rotation_energy[{theta}]")
    geo = svk.space.geometry()
    gsum = jnp.einsum("cq,cqad->ca", geo.weights, jnp.abs(geo.grads))
    s_grad = float(jnp.max(jnp.zeros(svk.space.dofmap.n_dofs).at[svk.space.cells.reshape(-1)].add(gsum.reshape(-1))))
    f_scale = (LAM + 2 * MU) * (2 * gnorm + gnorm**2) * (1 + gnorm) * s_grad
    f = jax.grad(lambda z: _elastic(svk, z))(u)
    assert_roundoff(
        float(jnp.max(jnp.abs(f))),
        scale=f_scale,
        n_ops=N_OPS_RES,
        dtype="float64",
        label=f"svk.rotation_force[{theta}]",
    )


def _uniaxial(nx=2, ny=2, a=0.25):
    """Homogeneous plane-strain uniaxial stretch: rollers on x = 0 (u_x = 0) and y = 0 (u_y = 0), traction on x = LX.

    ``F = diag(1 + a, 1 + b)``, ``E11 = ((1 + a)^2 - 1) / 2``, ``S22 = 0`` gives ``E22 = -lambda E11 / (lambda +
    2 mu)``, ``b = sqrt(1 + 2 E22) - 1``, ``P11 = (1 + a) (lambda (E11 + E22) + 2 mu E11)``. The nodal load is
    the consistent Q2 trace load ``P11 int phi_a ds`` (Simpson weights ``h/6, 4h/6, h/6`` per facet).
    """
    space = _space(nx, ny)
    left, bottom, right = _edge(space, 0, 0.0), _edge(space, 1, 0.0), _edge(space, 0, LX)
    svk = SaintVenantKirchhoff2D(
        space=space,
        rho_s=RHO,
        lame_mu=MU,
        lame_lambda=LAM,
        clamped_dofs=jnp.asarray(np.sort(np.concatenate([2 * left, 2 * bottom + 1])).astype(np.int32)),
        wet_nodes=jnp.asarray(right),
        newton=_newton(),
    )
    e11 = ((1 + a) ** 2 - 1) / 2
    e22 = -LAM * e11 / (LAM + 2 * MU)
    b = np.sqrt(1 + 2 * e22) - 1
    p11 = (1 + a) * (LAM * (e11 + e22) + 2 * MU * e11)
    h = LY / ny
    y = np.asarray(space.nodes)[right, 1]
    k = np.rint(y / (h / 2)).astype(int)
    wts = np.where(k % 2 == 1, 2 * h / 3, h / 3)
    wts = np.where((k == 0) | (k == 2 * ny), h / 6, wts)
    load = np.stack([p11 * wts, np.zeros_like(wts)], -1).reshape(-1)
    exact = np.asarray(space.nodes) * np.array([a, b])
    return svk, jnp.asarray(load), exact


def _cond_inf(svk, u):
    """Infinity-norm condition number of the free-dof Hessian of the elastic energy (the Newton Jacobian)."""
    free = np.flatnonzero(np.asarray(_clamped_mask(svk)).reshape(-1) == 0)
    hess = jax.jit(jax.hessian(lambda z: _elastic(svk, z.reshape(-1, 2))))(jnp.asarray(u).reshape(-1))
    h = np.asarray(hess)[np.ix_(free, free)]
    return float(np.linalg.norm(h, np.inf) * np.linalg.norm(np.linalg.inv(h), np.inf)), free.size


@pytest.mark.parametrize(
    "a", [pytest.param(0.05, marks=pytest.mark.slow), 0.25]
)  # 0.05 measured 10.0 s, 40.5 s on rerun (loaded laptop, 2026-11-28)
def test_static_uniaxial_exact(a):
    """Exact nonlinear solution: a homogeneous stretch is reproduced exactly by Q2, so ``static_solve`` returns it.

    Forward-error bound of the converged solve: ``|u - u_exact| <= cond_inf(K_T) gamma(n) max|u_exact|`` with
    ``K_T`` the free-dof tangent stiffness (Hessian of the elastic energy) at the exact solution.
    """
    svk, load, exact = _uniaxial(a=a)
    u = svk.static_solve(load, (0.0, 0.0), PARAMS)
    assert u.shape == exact.shape
    cond, nfree = _cond_inf(svk, exact)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(u) - exact))),
        scale=cond * float(np.max(np.abs(exact))),
        n_ops=N_OPS_RES + nfree,
        dtype="float64",
        label=f"svk.uniaxial[{a}]",
    )


def _force_scale(svk, u, f_ext):
    """Return the summed magnitude of the terms of the free-dof force balance at ``u``.

    ``(lambda + 2 mu) (2 g + g^2) (1 + g) max_a int |grad phi_a|`` bounds the summed ``|P : grad phi_a|`` terms of
    the internal force (``g = max |grad u|``), plus ``max |f_ext|``.
    """
    geo = svk.space.geometry()
    gsum = jnp.einsum("cq,cqad->ca", geo.weights, jnp.abs(geo.grads))
    s_grad = jnp.max(jnp.zeros(svk.space.dofmap.n_dofs).at[svk.space.cells.reshape(-1)].add(gsum.reshape(-1)))
    _, grad_u = svk.space.evaluate(u.reshape(-1))
    g = jnp.max(jnp.abs(grad_u))
    return float((svk.lame_lambda + 2 * svk.lame_mu) * (2 * g + g**2) * (1 + g) * s_grad + jnp.max(jnp.abs(f_ext)))


@pytest.mark.parametrize(
    "seed", [pytest.param(0, marks=pytest.mark.slow), 1]
)  # seed 0 measured 11.3 s, 49.8 s on rerun (loaded laptop, 2026-11-28)
def test_static_solve_stationary_potential(seed):
    """Static equilibrium is the stationary point of ``Pi(u) = W(u) - f_ext . u`` (principle of virtual work).

    The free-dof gradient ``grad W(u) - f_ext`` (``grad W`` by reverse mode through the stored energy, independent
    of the residual code path ``P = F S``) vanishes at the returned ``u`` to round-off; clamped dofs are zero.
    """
    svk = _cantilever()
    _, load = _random_state(svk, seed, amp=0.2)
    b = (0.3 * (seed + 1), -0.5)
    u = svk.static_solve(load, b, PARAMS)
    f_ext = _external(svk, load, b)
    g = jax.grad(lambda z: _elastic(svk, z))(u) - f_ext
    free = np.asarray(_clamped_mask(svk)) == 0
    assert np.all(np.asarray(u)[~free] == 0.0)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(g)[free]))),
        scale=_force_scale(svk, u, f_ext),
        n_ops=N_OPS_RES,
        dtype="float64",
        label=f"svk.static_stationary[{seed}]",
    )
    assert float(jnp.max(jnp.abs(u))) > 0.0


@pytest.mark.parametrize(
    "seed", [pytest.param(0, marks=pytest.mark.slow), 1, 2]
)  # seed 0 measured 33.9 s (loaded laptop, 2026-11-28)
def test_midpoint_equations(seed):
    """Discrete midpoint law of section 3.11 holds to round-off on the free dofs.

    ``u^{n+1} - u^n = dt v^{n+1/2}`` and ``M (v^{n+1} - v^n) = dt (-R_int(u^{n+1/2}) + f_ext + L)``, with ``M v`` and
    ``R_int`` from the energy gradients. Body force from ``params["body_force"]``. Scales: summed term
    magnitudes of each equation.
    """
    svk, dt = _cantilever(), 0.05
    (u0, v0), load = _random_state(svk, seed, amp=0.2)
    params = {"body_force": jnp.asarray([0.0, -0.7])}
    u1, v1 = svk.solve((u0, v0), load, dt, params)
    vm, um = 0.5 * (v0 + v1), 0.5 * (u0 + u1)
    kin = np.asarray(u1 - u0 - dt * vm)
    assert_roundoff(
        float(np.max(np.abs(kin))),
        scale=float(jnp.max(jnp.abs(u1) + jnp.abs(u0) + dt * jnp.abs(vm))),
        n_ops=8,
        dtype="float64",
        label=f"svk.kinematic[{seed}]",
    )
    f_ext = _external(svk, load, (0.0, -0.7))
    m1, m0 = _kinetic_grad(svk, v1), _kinetic_grad(svk, v0)
    dyn = m1 - m0 + dt * (jax.grad(lambda z: _elastic(svk, z))(um) - f_ext)
    free = np.asarray(_clamped_mask(svk)) == 0
    assert np.all(np.asarray(u1)[~free] == 0.0)
    assert np.all(np.asarray(v1)[~free] == 0.0)
    scale = float(jnp.max(jnp.abs(m1)) + jnp.max(jnp.abs(m0))) + dt * _force_scale(svk, um, f_ext)
    assert_roundoff(
        float(np.max(np.abs(np.asarray(dyn)[free]))),
        scale=scale,
        n_ops=N_OPS_RES,
        dtype="float64",
        label=f"svk.dynamic[{seed}]",
    )


@pytest.mark.parametrize(
    "seed", [pytest.param(3, marks=pytest.mark.slow), 4]
)  # seed 3 measured 20.3 s (loaded laptop, 2026-11-28)
def test_energy_split_identity(seed):
    """Midpoint energy split: the kinetic energy change is exactly the work of the midpoint force.

    ``E^{n+1} - E^n = W(u^{n+1}) - W(u^n) + (u^{n+1} - u^n) . (f_ext + L - R_int(u^{n+1/2}))`` to round-off, so the
    only energy error of the step is the midpoint quadrature of the line integral of ``grad W`` (zero for a
    quadratic energy; not exact for SVK, section 3.11). ``R_int = grad W`` by reverse mode. Scale: the summed
    magnitudes ``|K^{n+1}| + |K^n| + sum_i |du_i| (|R_i| + |f_i|)``.
    """
    svk, dt = _cantilever(), 0.05
    (u0, v0), load = _random_state(svk, seed, amp=0.3)
    u1, v1 = svk.solve((u0, v0), load, dt, PARAMS)
    f_ext = _external(svk, load, (0.0, 0.0))
    r = jax.grad(lambda z: _elastic(svk, z))(0.5 * (u0 + u1))
    du = u1 - u0
    k1 = svk.energy((jnp.zeros_like(u1), v1), PARAMS)
    k0 = svk.energy((jnp.zeros_like(u0), v0), PARAMS)
    total = svk.energy((u1, v1), PARAMS) - svk.energy((u0, v0), PARAMS)
    defect = total - (_elastic(svk, u1) - _elastic(svk, u0)) - jnp.vdot(du, f_ext - r)
    scale = float(jnp.abs(k1) + jnp.abs(k0) + jnp.sum(jnp.abs(du) * (jnp.abs(r) + jnp.abs(f_ext))))
    assert_roundoff(float(defect), scale=scale, n_ops=N_OPS_RES, dtype="float64", label=f"svk.energy_split[{seed}]")


@pytest.mark.slow  # ladder of 5 midpoint solves; timing recorded in the commit message
def test_energy_defect_order_per_step():
    """Per-step energy defect of the midpoint step is ``O(dt^3)`` (amendment 6 ladder, section 3.11).

    With no load and no body force the kinetic change is exactly ``-(u^{n+1} - u^n) . R_int(u^{n+1/2})``, so the
    one-step defect ``E^{n+1} - E^n`` is the midpoint quadrature error ``W'''(u^{n+1/2})[du, du, du] / 24`` of the
    quartic SVK energy, ``du = dt v^{n+1/2}``: third order per step (Simo and Tarnow 1992,
    doi:10.1007/BF00913408). Smooth data ``u^0 = 0.1 (x / 2)^2 (1, 1)``, ``v^0 = (x / 2)^2 (1, -1)`` on the free
    nodes; ``dt = 0.02 / 2^k``, ``k = 0..4`` (``omega_max dt0 = 0.26``). Expected order 3 within ``ORDER_SLACK``.
    """
    svk = _cantilever()
    free = 1.0 - _clamped_mask(svk)
    x = np.asarray(svk.space.nodes)[:, 0] / LX
    u0 = 0.1 * (x**2)[:, None] * jnp.asarray([1.0, 1.0]) * free
    v0 = (x**2)[:, None] * jnp.asarray([1.0, -1.0]) * free
    load: Load = jnp.zeros(2 * svk.wet_nodes.shape[0])
    e0 = float(svk.energy((u0, v0), PARAMS))
    dts = [0.02 / 2**k for k in range(5)]
    defects = [abs(float(svk.energy(svk.solve((u0, v0), load, dt, PARAMS), PARAMS)) - e0) for dt in dts]
    assert_convergence_order(
        dts,
        defects,
        expected=3.0,
        reference_abs=2.0 * e0,
        label="svk.energy_defect_per_step",
        dtype="float64",
        n_ops_hint=N_OPS_RES,
    )


@pytest.mark.slow  # measured 16.8 s (loaded laptop, 2026-11-28)
def test_tip_displacement_q2_exact():
    """``tip_displacement`` evaluates the Q2 field by the reference-element map: exact on ``u = (x^2, x y)``.

    Both components are in ``Q2`` on the affine cells, so the value at ``A = (1.3, 0.37)`` is
    ``(1.69, 0.481)`` to round-off; a node point returns the nodal value.
    """
    svk = _cantilever(_space(3, 2))
    u = svk.space.interpolate(lambda p: jnp.stack([p[:, 0] ** 2, p[:, 0] * p[:, 1]], -1)).reshape(-1, 2)
    val = svk.tip_displacement(u, (1.3, 0.37))
    assert val.shape == (2,)
    assert_array_roundoff(val, np.array([1.3**2, 1.3 * 0.37]), n_ops=64, dtype="float64", label="svk.tip_q2")
    node = svk.tip_displacement(u, (LX, LY))
    assert_array_roundoff(node, np.array([LX**2, LX * LY]), n_ops=64, dtype="float64", label="svk.tip_node")


def _with(**kw):
    space = kw.pop("space", _space())
    base = {
        "space": space,
        "rho_s": RHO,
        "lame_mu": MU,
        "lame_lambda": LAM,
        "clamped_dofs": jnp.asarray(2 * _edge(space, 0, 0.0)),
        "wet_nodes": jnp.asarray(_edge(space, 0, LX)),
        "newton": _newton(),
    }
    base.update(kw)
    return SaintVenantKirchhoff2D(**base)


def _bad_state():
    svk = _cantilever()
    n = svk.space.dofmap.n_dofs
    return svk.solve((jnp.zeros((n - 1, 2)), jnp.zeros((n - 1, 2))), jnp.zeros(2 * svk.wet_nodes.shape[0]), 0.1, None)


INVALID = {
    "rho_s_positive": (lambda: _with(rho_s=0.0), "rho_s"),
    "lame_mu_positive": (lambda: _with(lame_mu=0.0), "lame_mu"),
    "lame_bulk_positive": (lambda: _with(lame_lambda=-1.0), "lame_lambda"),
    "space_q2": (lambda: _with(space=_space(degree=1)), "space"),
    "space_two_components": (lambda: _with(space=_space(components=1)), "space"),
    "clamped_range": (lambda: _with(clamped_dofs=jnp.asarray([0, 10_000])), "clamped_dofs"),
    "wet_range": (lambda: _with(wet_nodes=jnp.asarray([-1, 2])), "wet_nodes"),
    "wet_unique": (lambda: _with(wet_nodes=jnp.asarray([2, 2])), "wet_nodes"),
    "state_shape": (_bad_state, "state"),
    "tip_outside": (lambda: _cantilever().tip_displacement(jnp.zeros((15, 2)), (2.5, 0.5)), "point"),
    "load_shape": (lambda: _cantilever().static_solve(jnp.zeros(3), (0.0, 0.0), None), "load"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.11 raise ValueError.

    ``rho_s > 0``, ``mu > 0``, ``lambda + mu > 0`` (plane-strain bulk modulus), a two-component Q2 space, dof and
    node indices in range and unique, state and load shapes, ``tip_displacement`` point inside the mesh.
    """
    fn, field = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        fn()


@pytest.mark.slow  # measured 12.8 s (loaded laptop, 2026-11-28)
def test_int_config_accepted():
    """Int static config is coerced to float and an int ``dt`` (ScalarLike) gives the float result bitwise."""
    svk = _cantilever(rho_s=2, mu=1, lam=2)
    assert isinstance(svk.rho_s, float)
    assert isinstance(svk.lame_mu, float)
    assert isinstance(svk.lame_lambda, float)
    ss, load = _random_state(svk, 5)
    a = svk.solve(ss, load, 1, PARAMS)
    b = svk.solve(ss, load, 1.0, PARAMS)
    assert all(bool(jnp.array_equal(p, q)) for p, q in zip(a, b, strict=True))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
@pytest.mark.slow  # measured 78.7 (f32), 26.6 (f64) s (loaded laptop, 2026-11-28)
def test_jit_eager_dtype(dtype):
    """D4 checklist: jit equals eager (round-off) and the dtype is preserved (float32 stays float32)."""
    svk = _cantilever()
    ss, load = _random_state(svk, 6, dtype=dtype)

    def run(s, ss, load):
        x: InterfaceVector = s.interface_displacement(s.solve(ss, load, 0.1, PARAMS))
        return x, s.predict(ss, 0.1), s.energy(ss, PARAMS), s.static_solve(load, (0.0, -0.1), PARAMS)

    eager = run(svk, ss, load)
    jitted = eqx.filter_jit(run)(svk, ss, load)
    for p, q in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert p.dtype == q.dtype == dtype
        assert_array_roundoff(q, p, n_ops=N_OPS_RES, dtype=dtype, label=f"svk.jit_eager[{jnp.dtype(dtype).name}]")


@pytest.mark.slow  # measured 26.5 s (loaded laptop, 2026-11-28)
def test_vmap_matches_loop():
    """D4 checklist: ``vmap`` over a batch of states and loads equals the per-sample loop (round-off)."""
    svk = _cantilever()
    states, loads = zip(*(_random_state(svk, s) for s in (7, 8)), strict=True)
    us = jnp.stack([s[0] for s in states])
    vs = jnp.stack([s[1] for s in states])
    ld = jnp.stack(loads)
    batched = jax.vmap(lambda u, v, lo: svk.solve((u, v), lo, 0.1, PARAMS))(us, vs, ld)
    for i in range(2):
        single = svk.solve((us[i], vs[i]), ld[i], 0.1, PARAMS)
        for p, q in zip(single, batched, strict=True):
            assert_array_roundoff(q[i], p, n_ops=N_OPS_RES, dtype="float64", label=f"svk.vmap[{i}]")
    e = jax.vmap(lambda u, v: svk.energy((u, v), PARAMS))(us, vs)
    assert e.shape == (2,)


@pytest.mark.slow  # measured 129.0 s (loaded laptop, 2026-11-28)
def test_check_grads_static_and_dynamic():
    """Implicit function theorem through the Newton solve (ImplicitAdjoint), checked by ``check_grads``.

    Order 1 in forward and reverse mode, of the static tip displacement and of the dynamic step, in the load.
    """
    svk = _cantilever()
    (u0, v0), load = _random_state(svk, 9)

    def static_tip(lo):
        return svk.tip_displacement(svk.static_solve(lo, (0.0, -0.2), PARAMS), (LX, LY / 2))

    def dyn_x(lo):
        return svk.interface_displacement(svk.solve((u0, v0), lo, 0.1, PARAMS))

    check_grads(static_tip, (load,), order=1, modes=("fwd", "rev"))
    check_grads(dyn_x, (load,), order=1, modes=("fwd", "rev"))


@pytest.mark.slow  # measured 12.7 s (loaded laptop, 2026-11-28)
def test_no_retracing():
    """D4 checklist: repeated jitted solves with the same shapes trace once."""
    svk = _cantilever()

    @eqx.debug.assert_max_traces(max_traces=1)
    def step(s, ss, load):
        return s.solve(ss, load, 0.1, PARAMS)

    f = eqx.filter_jit(step)
    for seed in (10, 11, 12):
        ss, load = _random_state(svk, seed)
        f(svk, ss, load)

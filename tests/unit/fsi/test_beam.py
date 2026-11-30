"""Unit tests of cfdlab.fsi.beam (contract docs/design/phase-7F.md revision 2, section 3.10).

``EulerBernoulliBeam`` discretizes ``rho_s h w_tt + EI w_xxxx = p`` with Hermite cubic elements (consistent mass
and stiffness by 4-point Gauss quadrature) and advances ``M u'' + K u = B L`` by the implicit midpoint rule
(Hairer, Lubich and Wanner 2006, doi:10.1007/3-540-30666-8). Checked: the textbook element matrices, a hand
load matrix and a hand step, the two discrete midpoint equations and the exact energy identity
``E^{n+1} - E^n = dt (B L) . v^{n+1/2}`` to round-off, fourth-order convergence of the first eigenfrequency to the
Euler-Bernoulli value (``cos(beta L) cosh(beta L) = 1`` clamped-clamped, ``= -1`` clamped-free, roots by brentq),
second-order convergence in time on a modal solution, and the D4 checklist (shape and dtype incl. vmap, jit equals
eager, ValueError rules, int config, check_grads, no retracing).
"""

from fractions import Fraction
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError
from scipy.linalg import eigh
from scipy.optimize import brentq

from cfdlab.fsi.base import AbstractStructurePartition, InterfaceVector, Load
from cfdlab.fsi.beam import EulerBernoulliBeam
from cfdlab.testing.tolerances import (
    assert_array_roundoff,
    assert_convergence_order,
    assert_positive,
    assert_roundoff,
)

pytestmark = pytest.mark.unit

PARAMS = None
SUPPORTS = ["clamped-clamped", "clamped-free"]


def _beam(n=4, supports: Any = "clamped-clamped", length=1.0, rho_s_h=0.7, ei=1.3):
    return EulerBernoulliBeam(n_elements=n, length=length, rho_s_h=rho_s_h, ei=ei, supports=supports)


def _random(beam, seed, dtype=jnp.float64):
    ku, kv, kl = jax.random.split(jax.random.key(seed), 3)
    nd, ni = beam.n_dof, beam.n_interface
    u = jax.random.normal(ku, (nd,), dtype)
    v = jax.random.normal(kv, (nd,), dtype)
    load: Load = jax.random.normal(kl, (ni,), dtype)
    return (u, v), load


def test_is_final_structure_partition():
    """Abstract/final rule: the beam implements every abstract method of AbstractStructurePartition."""
    assert issubclass(EulerBernoulliBeam, AbstractStructurePartition)
    assert not getattr(EulerBernoulliBeam, "__abstractmethods__", frozenset())
    assert isinstance(_beam(), AbstractStructurePartition)


@pytest.mark.parametrize(("supports", "n_dof", "n_if"), [("clamped-clamped", 6, 3), ("clamped-free", 8, 4)])
def test_dof_layout(supports, n_dof, n_if):
    """Layout: free dofs ``(w_i, theta_i)`` of the unconstrained nodes; the wetted nodes are those with free w.

    Four elements: clamped-clamped frees nodes 1..3 (6 dofs, 3 wetted), clamped-free frees nodes 1..4 (8, 4); the
    wetted coordinates are ``i h``.
    """
    beam = _beam(4, supports, length=2.0)
    assert beam.n_dof == n_dof
    assert beam.n_interface == n_if
    xw = beam.wet_coordinates()
    assert np.array_equal(xw, 0.5 * np.arange(1, n_if + 1))
    assert beam.mass_matrix().shape == beam.stiffness_matrix().shape == (n_dof, n_dof)
    assert beam.load_matrix().shape == (n_dof, n_if)


def test_element_matrices_hand_value():
    """Hermite cubic element matrices by Gauss 4 equal the closed forms (Przemieniecki 1968, ch. 11).

    Two elements of length ``h = 1`` clamped at both ends leave node 1 free: from ``M_e = rho h / 420 [156, 22h,
    54, -13h; ...]`` and ``K_e = EI / h^3 [12, 6h, -12, 6h; ...]`` the assembled free blocks are
    ``M = rho / 420 diag(312, 8)``, ``K = EI diag(24, 8)``. A clamped-free single element of length 1 gives the
    node-2 blocks ``M = rho / 420 [156, -22; -22, 4]``, ``K = EI [12, -6; -6, 4]``.
    """
    rho, ei = 0.7, 1.3
    cc = _beam(2, "clamped-clamped", length=2.0, rho_s_h=rho, ei=ei)
    cf = _beam(1, "clamped-free", length=1.0, rho_s_h=rho, ei=ei)
    cases = [
        (cc.mass_matrix(), rho / 420 * np.diag([312.0, 8.0])),
        (cc.stiffness_matrix(), ei * np.diag([24.0, 8.0])),
        (cf.mass_matrix(), rho / 420 * np.array([[156.0, -22.0], [-22.0, 4.0]])),
        (cf.stiffness_matrix(), ei * np.array([[12.0, -6.0], [-6.0, 4.0]])),
    ]
    for k, (got, ref) in enumerate(cases):
        assert_array_roundoff(got, ref, n_ops=64, dtype="float64", label=f"beam.element_matrix[{k}]")


@pytest.mark.parametrize("supports", SUPPORTS)
def test_matrices_symmetric_positive_definite(supports):
    """Clamping removes the rigid modes: M and K are exactly symmetric and positive definite (float64 eigvalsh)."""
    beam = _beam(8, supports)
    for name, a in (("mass", beam.mass_matrix()), ("stiffness", beam.stiffness_matrix())):
        assert np.array_equal(a, a.T)
        lam = np.linalg.eigvalsh(a)
        assert_positive(lam, scale=float(np.max(lam)), label=f"beam.{name}.spd[{supports}]")


def test_load_matrix_hand_value():
    """Consistent load of a linear pressure hat lumped to the deflection dofs (rotation rows zero).

    Per element ``int N_w1 phi_a = 7h/20``, ``int N_w1 phi_b = 3h/20``. Clamped-clamped, two elements, ``h = 1``:
    the hat of node 1 gives ``7/20 + 7/20 = 7/10``. Clamped-free, one element, ``h = 1``: the tip hat gives
    ``7/20``. Clamped-clamped, three elements, ``h = 1``: ``B_w = [[7/10, 3/20], [3/20, 7/10]]``.
    """
    cases = [
        (_beam(2, "clamped-clamped", length=2.0), [[0.7], [0.0]]),
        (_beam(1, "clamped-free", length=1.0), [[0.35], [0.0]]),
        (_beam(3, "clamped-clamped", length=3.0), [[0.7, 0.15], [0.0, 0.0], [0.15, 0.7], [0.0, 0.0]]),
    ]
    for k, (beam, ref) in enumerate(cases):
        assert_array_roundoff(beam.load_matrix(), np.array(ref), n_ops=32, dtype="float64", label=f"beam.load[{k}]")


def test_solve_hand_value():
    """One midpoint step by hand: two elements, ``h = 1``, clamped-clamped, ``rho = EI = dt = 1``.

    ``M = diag(312, 8) / 420``, ``K = diag(24, 8)``, ``u^n = (1, 1/2)``, ``v^n = 0``, ``L = 1`` so ``B L = (7/10,
    0)``. ``(M + K / 4) dv = dt (B L - K u^n)``: ``dv_w = (7/10 - 24) / (312/420 + 6)``, ``dv_theta = -4 /
    (8/420 + 2)``, ``u^{n+1} = u^n + dv / 2``. Reference in exact rationals.
    """
    beam = _beam(2, "clamped-clamped", length=2.0, rho_s_h=1.0, ei=1.0)
    u1, v1 = beam.solve((jnp.asarray([1.0, 0.5]), jnp.zeros(2)), jnp.asarray([1.0]), 1.0, PARAMS)
    dvw = (Fraction(7, 10) - 24) / (Fraction(312, 420) + 6)
    dvt = Fraction(-4) / (Fraction(8, 420) + 2)
    v_ref = np.array([float(dvw), float(dvt)])
    u_ref = np.array([float(1 + dvw / 2), float(Fraction(1, 2) + dvt / 2)])
    assert_array_roundoff(v1, v_ref, n_ops=beam.ops_per_solve(), dtype="float64", label="beam.hand.v")
    assert_array_roundoff(u1, u_ref, n_ops=beam.ops_per_solve(), dtype="float64", label="beam.hand.u")


def test_accessors_hand_value():
    """Section 3.10: interface x = wetted deflections, predictor ``x + dt v``, energy ``v M v / 2 + u K u / 2``.

    Two elements, ``h = 1``, clamped-clamped, ``rho = 420``, ``EI = 1``: ``u = (1, 2)``, ``v = (2, -1)``, ``dt =
    1/2``: x = 1, predictor 2, energy ``(312 * 4 + 8 * 1) / 2 + (24 + 8 * 4) / 2 = 628 + 28 = 656``.
    """
    beam = _beam(2, "clamped-clamped", length=2.0, rho_s_h=420.0, ei=1.0)
    ss = (jnp.asarray([1.0, 2.0]), jnp.asarray([2.0, -1.0]))
    assert np.array_equal(np.asarray(beam.interface_displacement(ss)), [1.0])
    assert np.array_equal(np.asarray(beam.predict(ss, 0.5)), [2.0])
    assert_roundoff(float(beam.energy(ss, PARAMS)) - 656.0, scale=656.0, n_ops=32, dtype="float64", label="beam.e")
    assert isinstance(beam.ops_per_solve(), int)
    assert beam.ops_per_solve() > 0


@pytest.mark.parametrize("supports", SUPPORTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_midpoint_equations(supports, seed):
    """Discrete law of section 3.10: both midpoint equations hold to round-off.

    ``u^{n+1} - u^n = dt v^{n+1/2}`` and ``M (v^{n+1} - v^n) = dt (B L^{n+1/2} - K u^{n+1/2})``; the dynamic
    scale is the sum of the magnitudes of the cancelling terms.
    """
    beam, dt = _beam(6, supports), 0.05
    ss, load = _random(beam, seed)
    u1, v1 = beam.solve(ss, load, dt, PARAMS)
    u0, v0 = (np.asarray(a) for a in ss)
    u1, v1 = np.asarray(u1), np.asarray(v1)
    m, k, b = beam.mass_matrix(), beam.stiffness_matrix(), beam.load_matrix()
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    kin = u1 - u0 - dt * vm
    assert_roundoff(
        float(np.max(np.abs(kin))),
        scale=float(np.max(np.abs(u1) + np.abs(u0) + dt * np.abs(vm))),
        n_ops=beam.ops_per_solve(),
        dtype="float64",
        label=f"beam.kinematic[{supports},{seed}]",
    )
    f = b @ np.asarray(load)
    dyn = m @ (v1 - v0) - dt * (f - k @ um)
    scale = np.abs(m) @ (np.abs(v1) + np.abs(v0)) + dt * (np.abs(f) + np.abs(k) @ np.abs(um))
    assert_roundoff(
        float(np.max(np.abs(dyn))),
        scale=float(np.max(scale)),
        n_ops=beam.ops_per_solve(),
        dtype="float64",
        label=f"beam.dynamic[{supports},{seed}]",
    )


@pytest.mark.parametrize("supports", SUPPORTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_energy_identity(supports, seed):
    """Energy identity of the midpoint rule for a linear structure, to round-off.

    ``E^{n+1} - E^n = dt (B L^{n+1/2}) . v^{n+1/2}``, ``E = v M v / 2 + u K u / 2``; scale the sum of the
    magnitudes of the three terms.
    """
    beam, dt = _beam(6, supports), 0.05
    ss, load = _random(beam, seed)
    ss1 = beam.solve(ss, load, dt, PARAMS)
    vm = 0.5 * (ss[1] + ss1[1])
    e0, e1 = beam.energy(ss, PARAMS), beam.energy(ss1, PARAMS)
    work = dt * jnp.vdot(jnp.asarray(beam.load_matrix()) @ load, vm)
    assert_roundoff(
        float(e1 - e0 - work),
        scale=float(jnp.abs(e1) + jnp.abs(e0) + jnp.abs(work)),
        n_ops=beam.ops_per_solve(),
        dtype="float64",
        label=f"beam.energy_identity[{supports},{seed}]",
    )


@pytest.mark.parametrize(
    ("supports", "rhs", "bracket"), [("clamped-clamped", 1.0, (4.0, 5.0)), ("clamped-free", -1.0, (1.0, 3.0))]
)
def test_first_frequency_fourth_order(supports, rhs, bracket):
    """Hermite cubic eigenvalues converge as ``h^{2(p + 1 - m)} = h^4`` (p = 3, m = 2; Strang and Fix 1973).

    The exact first mode solves ``cos(beta L) cosh(beta L) = rhs`` (clamped-clamped ``+1``, clamped-free
    ``-1``), ``omega^2 = beta^4 EI / (rho h_s)``; brentq (default tolerances) on the stated bracket.
    Relative error of the lowest generalized eigenvalue of ``(K, M)`` over 4, 8, 16, 32 elements.
    """
    length, rho, ei = 1.0, 0.7, 1.3
    bl = cast(float, brentq(lambda z: np.cos(z) * np.cosh(z) - rhs, *bracket))
    lam_exact = (bl / length) ** 4 * ei / rho
    hs, errs = [], []
    for n in (4, 8, 16, 32):
        beam = _beam(n, supports, length=length, rho_s_h=rho, ei=ei)
        lam = eigh(beam.stiffness_matrix(), beam.mass_matrix(), eigvals_only=True)[0]
        hs.append(length / n)
        errs.append(abs(lam / lam_exact - 1.0))
    assert_convergence_order(hs, errs, expected=4.0, reference_abs=1.0, label=f"beam.omega1_order[{supports}]")


def _rollout(beam, ss, load, dt, n):
    def step(_, s):
        return beam.solve(s, load, dt, PARAMS)

    return eqx.filter_jit(lambda s: jax.lax.fori_loop(0, n, step, s))(ss)


@pytest.mark.parametrize("supports", SUPPORTS)
def test_second_order_in_time(supports):
    """Implicit midpoint is second order on the semi-discrete ODE ``M u'' + K u = B L``.

    Initial state ``u^0 = u_s + phi_1``, ``v^0 = 0`` with the static solution ``K u_s = B L`` and the first
    generalized eigenvector ``phi_1`` of ``(K, M)``: the exact solution is ``u_s + phi_1 cos(omega_1 t)`` because
    M and K are simultaneously diagonal in the modes. Max-norm error at ``t = 1`` over ``dt = 1/16 .. 1/128``.
    """
    beam = _beam(4, supports, rho_s_h=1.0, ei=0.01)
    m, k, b = beam.mass_matrix(), beam.stiffness_matrix(), beam.load_matrix()
    lam, phi = eigh(k, m)
    load = np.linspace(0.5, 1.0, beam.n_interface)
    us = np.linalg.solve(k, b @ load)
    exact = us + phi[:, 0] * np.cos(np.sqrt(lam[0]))
    ss0 = (jnp.asarray(us + phi[:, 0]), jnp.zeros(beam.n_dof))
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        u, _ = _rollout(beam, ss0, jnp.asarray(load), 1.0 / n, n)
        hs.append(1.0 / n)
        errs.append(float(np.max(np.abs(np.asarray(u) - exact))))
    ref = float(np.max(np.abs(exact)))
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=ref, label=f"beam.midpoint_order[{supports}]")


INVALID = {
    "n_elements_cc_at_least_2": (lambda: _beam(1, "clamped-clamped"), "n_elements"),
    "n_elements_cf_at_least_1": (lambda: _beam(0, "clamped-free"), "n_elements"),
    "length_positive": (lambda: _beam(length=0.0), "length"),
    "rho_s_h_positive": (lambda: _beam(rho_s_h=-1.0), "rho_s_h"),
    "ei_positive": (lambda: _beam(ei=0.0), "ei"),
    "supports_known": (lambda: _beam(supports="pinned-pinned"), "supports"),
    "state_shape": (lambda: _beam(4).solve((jnp.zeros(4), jnp.zeros(4)), jnp.zeros(3), 0.1, PARAMS), "n_dof"),
    "load_shape": (lambda: _beam(4).solve((jnp.zeros(6), jnp.zeros(6)), jnp.zeros(4), 0.1, PARAMS), "n_interface"),
}


@pytest.mark.parametrize("rule", sorted(INVALID))
def test_invalid_config_raises(rule):
    """Value-range rules of section 3.10 (sizes, positive properties, known supports, state and load shapes) raise.

    The typecheck hook may reject the unknown ``supports`` literal first (TypeCheckError naming the field).
    """
    fn, field = INVALID[rule]
    errors = (ValueError, TypeCheckError) if rule == "supports_known" else ValueError
    with pytest.raises(errors, match=field):
        fn()


def test_int_config_accepted():
    """Int static config is coerced to float and an int ``dt`` (ScalarLike) gives the float result bitwise."""
    beam = EulerBernoulliBeam(n_elements=2, length=2, rho_s_h=1, ei=1, supports="clamped-clamped")
    assert isinstance(beam.length, float)
    assert isinstance(beam.rho_s_h, float)
    assert isinstance(beam.ei, float)
    ss = (jnp.asarray([1.0, 0.5]), jnp.zeros(2))
    a = beam.solve(ss, jnp.asarray([1.0]), 1, PARAMS)
    b = beam.solve(ss, jnp.asarray([1.0]), 1.0, PARAMS)
    assert all(bool(jnp.array_equal(p, q)) for p, q in zip(a, b, strict=True))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_jit_eager_dtype(dtype):
    """D4 checklist: jit equals eager and the dtype is preserved (float32 stays float32) for every method."""
    beam = _beam(3)
    ss, load = _random(beam, 3, dtype)
    eager = (beam.solve(ss, load, 0.25, PARAMS), beam.predict(ss, 0.25), beam.energy(ss, PARAMS))
    jitted = eqx.filter_jit(lambda b, s, ld: (b.solve(s, ld, 0.25, PARAMS), b.predict(s, 0.25), b.energy(s, PARAMS)))(
        beam, ss, load
    )
    for p, q in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert p.dtype == q.dtype == dtype
        assert_array_roundoff(p, q, n_ops=beam.ops_per_solve(), dtype=np.dtype(dtype).name, label="beam.jit_eager")
    x: InterfaceVector = beam.interface_displacement(jitted[0])
    assert x.shape == (beam.n_interface,)
    assert x.dtype == dtype


def test_vmap_batch():
    """D4 checklist: vmap over a batch of states and loads equals the per-sample solve, shapes ``(batch, n_dof)``."""
    beam = _beam(3)
    us = jnp.arange(12.0).reshape(3, 4) / 10
    vs = -0.5 * us
    loads = jnp.ones((3, 2))
    u1, v1 = jax.vmap(lambda u, v, ld: beam.solve((u, v), ld, 0.2, PARAMS))(us, vs, loads)
    e = jax.vmap(lambda u, v: beam.energy((u, v), PARAMS))(us, vs)
    x = jax.vmap(lambda u, v: beam.interface_displacement((u, v)))(us, vs)
    assert u1.shape == v1.shape == (3, 4)
    assert e.shape == (3,)
    assert x.shape == (3, 2)
    for i in range(3):
        ui, vi = beam.solve((us[i], vs[i]), loads[i], 0.2, PARAMS)
        assert_array_roundoff(u1[i], ui, n_ops=beam.ops_per_solve(), dtype="float64", label="beam.vmap.u")
        assert_array_roundoff(v1[i], vi, n_ops=beam.ops_per_solve(), dtype="float64", label="beam.vmap.v")


@pytest.mark.slow  # 10.3 s, 54 s and 33 s measured on the loaded laptop (finite-difference sweeps)
def test_check_grads():
    """D4 checklist: solve and energy are differentiable in state, load and dt (fwd and rev, order 1)."""
    beam = _beam(3, "clamped-free")

    def f(u, v, ld, dt):
        u, v, ld, dt = jnp.asarray(u), jnp.asarray(v), jnp.asarray(ld), jnp.asarray(dt)  # why: hook wants jax Arrays
        u1, v1 = beam.solve((u, v), ld, dt, PARAMS)
        return jnp.sum(u1**2) + jnp.vdot(beam.interface_displacement((u1, v1)), ld) + beam.energy((u1, v1), PARAMS)

    (u, v), ld = _random(beam, 4)
    check_grads(jax.jit(f), (u, v, ld, jnp.asarray(0.3)), order=1, modes=("fwd", "rev"))


def test_no_retrace():
    """D4 checklist: repeated solves with the same shapes compile once."""
    beam = _beam(4)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(ss, load, dt):
        return beam.solve(ss, load, dt, PARAMS)

    for seed in range(3):
        ss, load = _random(beam, seed)
        jax.block_until_ready(run(ss, load, jnp.asarray(0.1 * (seed + 1))))

"""Reverse mode through ``integrate(..., checkpoint_inner=True)`` for every Phase 02 stepper.

Contract: docs/design/phase-02.md section 8 declares ``vjp_checkpointed`` (reverse mode through
``cfdlab.time.integrate`` with two-level checkpointing) for every explicit, SSP, ETD, Verlet,
implicit and IMEX stepper; the module docstrings of cfdlab.time.explicit, ssp, exponential,
symplectic, implicit and imex repeat it. Two laws are checked per stepper.

1. Rematerialization changes memory, not values (Griewank and Walther 2000): ``jax.grad`` of the
   scalar loss ``J = sum(leaves(s_final)^2) + sum(snapshots)`` with respect to the initial state and
   ``params`` is the same with ``checkpoint_inner=True`` and ``False`` to round-off. The run has
   ``N_SNAPSHOTS = 4`` segments of ``EVERY = 4`` steps, so each segment is replayed in the reverse
   sweep and the stepper state (``BDF2State``, ``ETDCoefficients``, ``VerletState``) is carried across
   inner steps and segment boundaries.
2. Taylor's theorem: for a gradient ``g`` that is the true derivative of ``J``, the remainders
   ``r0(h) = |J(theta + h d) - J(theta)|`` and ``r1(h) = |J(theta + h d) - J(theta) - h g.d|`` decay as
   ``O(h)`` and ``O(h^2)`` (``assert_taylor_slopes``, ``hs = 1e-2 / 2^k``, ``k = 0..4``, ``d`` from
   ``jax.random.key(2)``), for one stepper per family (RK4, SSPRK3, ETDRK4, VelocityVerlet, BDF2,
   SDIRK3, IMEXARK3), so the checkpointed gradient is not trivially zero and matches finite
   differences.

Models: ``StiffRelaxation`` (``cfdlab.testing.problems``, ``params["eps"]``, nonlinear implicit part) for
the explicit, SSP, implicit and IMEX steppers; ``CubicDecay`` (Phase 00 fixture, ``params["k"]``) as the
nonlinear part ``N`` of the ETD steppers with ``L = diag(params["lam"])``, the stepper rebuilt from
``params`` so the gradient also flows through the contour-averaged ETD coefficients; a local Duffing
oscillator for ``VelocityVerlet`` (no separable problem model has differentiable parameters). The
implicit and IMEX steppers use the dense ``NewtonSolver`` configuration of tests/unit/time/test_implicit.py
and test_imex.py. Scope exception: this file parametrizes over stepper classes, not ``registry.select``
(``registry.ALL == ()`` in Phase 02, contract section 9).

References
----------
- Griewank, A. and Walther, A. (2000), Algorithm 799: revolve, ACM Trans. Math. Softw. 26, 19-45.
  doi:10.1145/347837.347846
- Higham, N. J. (2002), Accuracy and Stability of Numerical Algorithms, 2nd ed., SIAM.
  doi:10.1137/1.9780898718027
"""

from collections.abc import Callable
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from cfdlab.core.interfaces import AbstractModel, AbstractObservable, SnapshotRecorder, SolverMetadata
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.jfnk import NewtonSolver
from cfdlab.testing.fixtures import CubicDecay
from cfdlab.testing.problems import StiffRelaxation
from cfdlab.testing.tolerances import assert_array_roundoff, assert_taylor_slopes
from cfdlab.time.explicit import RK2, RK4, ForwardEuler, LowStorageRK3
from cfdlab.time.exponential import ETD1, ETDRK2, ETDRK3, ETDRK4, DiagonalLinearOperator
from cfdlab.time.imex import IMEXARK3, IMEXARS222
from cfdlab.time.implicit import BDF2, SDIRK2, SDIRK3, BackwardEuler, CrankNicolson
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK2, SSPRK3
from cfdlab.time.symplectic import VelocityVerlet

pytestmark = pytest.mark.ad

# Requested solver tolerances (solver configuration, not assertion tolerances; design section 2.2),
# as in tests/unit/time/test_implicit.py and test_imex.py.
NEWTON_RTOL = 1.0e-12
NEWTON_ATOL = 1.0e-12
NEWTON_MAX_STEPS = 20
# ETD contour configuration of tests/unit/time/test_exponential.py.
ETD_POINTS = 32
ETD_RADIUS = 1.0

N_SNAPSHOTS = 4
EVERY = 4
N_STEPS = N_SNAPSHOTS * EVERY
DT = 0.02
EPS = 0.25  # StiffRelaxation: 2 eps = 0.5 > DT, so every explicit stepper is stable
TAYLOR_HS = [1.0e-2 / 2**k for k in range(5)]

_META = SolverMetadata(
    key="test.checkpointed_local",
    family="toy",
    equations="local",
    ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


class Duffing(AbstractModel[tuple[jax.Array, jax.Array]]):
    """Final test model. Separable Duffing oscillator ``q' = p``, ``p' = -k q - g q^3`` (``params["k"]``, ``["g"]``)."""

    metadata: ClassVar[SolverMetadata] = _META

    def explicit_rhs(self, s, t, params):
        """Return ``(p, -k q - g q^3)``."""
        q, p = s
        return (p, -params["k"] * q - params["g"] * q**3)

    def implicit_rhs(self, s, t, params):
        """Return zeros (fully explicit model)."""
        q, p = s
        return (jnp.zeros_like(q), jnp.zeros_like(p))

    def max_stable_dt(self, s, params):
        """Return the linearized Verlet bound ``2 / sqrt(k + 3 g max q^2)``."""
        return 2.0 / jnp.sqrt(params["k"] + 3.0 * params["g"] * jnp.max(s[0] ** 2))

    def conserved_totals(self, s):
        """Return an empty array: no conserved total is claimed."""
        return jnp.zeros((0,), s[0].dtype)

    def ops_per_step(self) -> int:
        """Return 8: one force evaluation with rounding margin."""
        return 8


class LeafSum(AbstractObservable):
    """Final test observable. Sum of every entry of every state leaf (``TotalMass`` for PyTree states)."""

    name: ClassVar[str] = "leaf_sum"
    units: ClassVar[str] = "1"

    def __call__(self, s, t, params):
        """Return ``sum over leaves of sum(leaf)``."""
        return jnp.sum(jnp.stack([jnp.sum(leaf) for leaf in jax.tree.leaves(s)]))


def _newton() -> NewtonSolver:
    return NewtonSolver(
        rtol=NEWTON_RTOL,
        atol=NEWTON_ATOL,
        max_steps=NEWTON_MAX_STEPS,
        linear_solver=DenseLU(throw=True),
        adjoint_solver=DenseLU(throw=True),
        throw=True,
    )


def _etd(cls: Any) -> Callable[[Any], Any]:
    return lambda params: cls(linear=DiagonalLinearOperator(params["lam"]), n_points=ETD_POINTS, radius=ETD_RADIUS)


def _fixed(stepper: Any) -> Callable[[Any], Any]:
    return lambda params: stepper


RELAX = StiffRelaxation()
RELAX_STATE = jnp.asarray([0.8, 0.3])
RELAX_PARAMS = {"eps": jnp.asarray(EPS)}
CUBIC = CubicDecay()
CUBIC_STATE = jnp.linspace(0.5, 1.5, 6)
CUBIC_PARAMS = {"k": jnp.asarray(0.7), "lam": jnp.linspace(-4.0, -0.5, 6)}
DUFFING = Duffing()
DUFFING_STATE = (jnp.asarray([1.0, -0.5]), jnp.asarray([0.0, 0.3]))
DUFFING_PARAMS = {"k": jnp.asarray(1.3), "g": jnp.asarray(0.4)}

# name -> (model, stepper factory of params, initial state, params, evaluations e per step).
# e counts right-hand-side evaluations, 3 per implicit stage solve (the convention of
# tests/unit/time/test_implicit.py and test_imex.py, design section 10).
CASES: dict[str, tuple[Any, Callable[[Any], Any], Any, Any, int]] = {
    "ForwardEuler": (RELAX, _fixed(ForwardEuler()), RELAX_STATE, RELAX_PARAMS, 1),
    "RK2": (RELAX, _fixed(RK2()), RELAX_STATE, RELAX_PARAMS, 2),
    "RK4": (RELAX, _fixed(RK4()), RELAX_STATE, RELAX_PARAMS, 4),
    "LowStorageRK3": (RELAX, _fixed(LowStorageRK3()), RELAX_STATE, RELAX_PARAMS, 3),
    "SSPRK2": (RELAX, _fixed(SSPRK2()), RELAX_STATE, RELAX_PARAMS, 2),
    "SSPRK3": (RELAX, _fixed(SSPRK3()), RELAX_STATE, RELAX_PARAMS, 3),
    "ETD1": (CUBIC, _etd(ETD1), CUBIC_STATE, CUBIC_PARAMS, 1),
    "ETDRK2": (CUBIC, _etd(ETDRK2), CUBIC_STATE, CUBIC_PARAMS, 2),
    "ETDRK3": (CUBIC, _etd(ETDRK3), CUBIC_STATE, CUBIC_PARAMS, 3),
    "ETDRK4": (CUBIC, _etd(ETDRK4), CUBIC_STATE, CUBIC_PARAMS, 4),
    "VelocityVerlet": (DUFFING, _fixed(VelocityVerlet()), DUFFING_STATE, DUFFING_PARAMS, 2),
    "BackwardEuler": (RELAX, _fixed(BackwardEuler(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 3),
    "CrankNicolson": (RELAX, _fixed(CrankNicolson(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 4),
    "SDIRK2": (RELAX, _fixed(SDIRK2(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 6),
    "SDIRK3": (RELAX, _fixed(SDIRK3(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 9),
    "BDF2": (RELAX, _fixed(BDF2(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 3),
    "IMEXARS222": (RELAX, _fixed(IMEXARS222(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 9),
    "IMEXARK3": (RELAX, _fixed(IMEXARK3(solver=_newton())), RELAX_STATE, RELAX_PARAMS, 13),
}
NAMES = list(CASES)
TAYLOR_NAMES = ["RK4", "SSPRK3", "ETDRK4", "VelocityVerlet", "BDF2", "SDIRK3", "IMEXARK3"]


def _loss(name: str, ckpt: bool) -> Callable[[Any, Any], jax.Array]:
    """Return ``J(s0, params) = sum(leaves(s_final)^2) + sum(LeafSum snapshots)``."""
    model, make_stepper, _, _, _ = CASES[name]
    rec = SnapshotRecorder(observables=(LeafSum(),), every=EVERY)

    def J(s0: Any, params: Any) -> jax.Array:
        s, (snaps,) = integrate(
            model,
            make_stepper(params),
            s0,
            t0=0.0,
            dt=DT,
            n_snapshots=N_SNAPSHOTS,
            recorder=rec,
            params=params,
            checkpoint_inner=ckpt,
        )
        return jnp.sum(jnp.stack([jnp.sum(leaf**2) for leaf in jax.tree.leaves(s)])) + jnp.sum(snaps)

    return J


def _n_ops(name: str) -> int:
    """Round-off budget of the gradient (Higham 2002, gamma_n of the longest dependent chain).

    One step is a chain of ``e`` right-hand-side evaluations of ``ops_per_step`` operations each plus
    ``8 e + 8`` for the stage combinations and the update (test_implicit.py convention). The gradient
    composes ``N_STEPS`` step Jacobians in the forward pass and ``N_STEPS`` transposed ones in the
    reverse sweep, hence the factor ``2 N_STEPS``. Both runs execute the same operations; only XLA's
    scheduling of the replayed segments may differ, so their difference is bounded by twice this
    budget at most and the single-sided bound below is conservative.
    """
    model, _, _, _, e = CASES[name]
    return 2 * N_STEPS * (e * model.ops_per_step() + 8 * e + 8)


@pytest.mark.parametrize("name", NAMES)
def test_checkpointed_gradient_equals_plain(name):
    """Rematerialization changes memory, not values (Griewank and Walther 2000): equal gradients to round-off."""
    _, _, s0, params, _ = CASES[name]
    g_ck = jax.jit(jax.grad(_loss(name, True), argnums=(0, 1)))(s0, params)
    g_pl = jax.jit(jax.grad(_loss(name, False), argnums=(0, 1)))(s0, params)
    flat_ck, _ = ravel_pytree(g_ck)
    flat_pl, _ = ravel_pytree(g_pl)
    assert flat_ck.shape == ravel_pytree((s0, params))[0].shape
    assert float(jnp.max(jnp.abs(flat_pl))) > 0.0
    assert_array_roundoff(flat_ck, flat_pl, n_ops=_n_ops(name), dtype="float64", label=f"ckpt_vs_plain.{name}")


@pytest.mark.parametrize("name", TAYLOR_NAMES)
def test_checkpointed_gradient_taylor(name):
    """Taylor's theorem: r0 = O(h) and r1 = O(h^2) for the checkpointed reverse-mode gradient."""
    _, _, s0, params, _ = CASES[name]
    theta0, unravel = ravel_pytree((s0, params))
    J = _loss(name, True)

    def loss(theta: jax.Array) -> jax.Array:
        s, p = unravel(theta)
        return J(s, p)

    f = jax.jit(loss)
    g = jax.jit(jax.grad(loss))(theta0)
    d = jax.random.normal(jax.random.key(2), theta0.shape, theta0.dtype)
    j0 = float(f(theta0))
    dj = float(jnp.vdot(g, d))
    assert abs(dj) > 0.0
    r0, r1 = [], []
    for h in TAYLOR_HS:
        jh = float(f(theta0 + h * d))
        r0.append(abs(jh - j0))
        r1.append(abs(jh - j0 - h * dj))
    assert_taylor_slopes(TAYLOR_HS, np.asarray(r0), np.asarray(r1), scale=abs(j0), label=f"ckpt_taylor.{name}")

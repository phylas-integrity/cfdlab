"""IMEX ARS(2,2,2) is asymptotic preserving on a stiff relaxation problem (criterion P02-C04).

``StiffRelaxation`` is ``x' = -y``, ``y' = x + (sin x - y)/eps`` with the relaxation term treated
implicitly. Substituting ``y = sin x + eps h(x)`` and ``x' = -y`` gives the slow manifold
``y = sin x + eps (x + sin x cos x) + O(eps^2)`` and, as ``eps -> 0``, the reduced equation
``x' = -sin x`` with solution ``x(t) = 2 arctan(tan(x0/2) e^{-t})``. An asymptotic-preserving scheme
(Jin 1999) at a fixed ``dt`` independent of ``eps`` (i) keeps every step on the slow manifold to
``O(eps)`` uniformly in ``eps`` and (ii) converges, as ``eps -> 0``, to a consistent discretization
of the reduced equation with the design order. ARS(2,2,2) (Ascher, Ruuth and Spiteri 1997, section
2.6) is globally stiffly accurate, which gives both (Pareschi and Russo 2005); the implicit stages
are linearly implicit (``OneStepNewton`` with a dense LU solve), exact here because the stage
equation is affine in ``y`` given ``x``. A negative control shows that an explicit scheme (``RK2``)
blows up at ``dt = 1.6e4 eps``.

Start ``x0 = pi/2``, ``y0 = sin x0`` (well prepared), ``T = 1``, ``dt = T/N``; every step is taken
through ``cfdlab.time.integrate`` with a snapshot after every step, so the manifold deviation is
checked at all ``N + 1`` states. The contract is docs/design/phase-02.md revision 3, section 10
P02-C04 and section 11 findings 3 and 11. No reference-registry key is used (every expected value
is derived). IMEXARK3 is not gated: it is not globally stiffly accurate (section 11, finding 4).

References
----------
- Ascher, U. M., Ruuth, S. J. and Spiteri, R. J. (1997), Implicit-explicit Runge-Kutta methods for
  time-dependent partial differential equations, Applied Numerical Mathematics 25, 151-167.
  doi:10.1016/S0168-9274(97)00056-1
- Jin, S. (1999), Efficient asymptotic-preserving (AP) schemes for some multiscale kinetic
  equations, SIAM Journal on Scientific Computing 21, 441-454. doi:10.1137/S1064827598334599
- Pareschi, L. and Russo, G. (2005), Implicit-explicit Runge-Kutta schemes and applications to
  hyperbolic systems with relaxation, Journal of Scientific Computing 25, 129-155.
  doi:10.1007/s10915-004-4636-4
"""

import functools
import math
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractObservable, AbstractTimeStepper, Params, SnapshotRecorder
from cfdlab.linalg.dense import DenseLU
from cfdlab.nonlinear.linearized import OneStepNewton
from cfdlab.testing.problems import StiffRelaxation
from cfdlab.testing.tolerances import assert_convergence_order, roundoff_atol
from cfdlab.time.explicit import RK2
from cfdlab.time.imex import IMEXARS222
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.verification

DTYPE = "float64"
X0 = math.pi / 2
T_FINAL = 1.0
MANIFOLD_EPS = (1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12)
MANIFOLD_N = (8, 16, 32, 64, 128, 256)
LIMIT_EPS = (1.0e-10, 1.0e-12)
LIMIT_N = (16, 32, 64, 128, 256)
LIMIT_ORDER = 2.0
# derived manifold bound on r = max_n |y_n - sin x_n| / eps: max of x + sin x cos x on 0 < x <= pi/2
# is pi/2, plus 1/2 for the initial layer of the well-prepared start (section 10 P02-C04)
MANIFOLD_BOUND = math.pi / 2 + 0.5
EVALS_PER_STEP = 5  # e = 3 explicit evaluations + 2 one-solve implicit stages (OneStepNewton)
CONTROL_EPS = 1.0e-6
CONTROL_N = 64  # dt = 1/64 = 1.6e4 eps

MODEL = StiffRelaxation()
IMEX = IMEXARS222(solver=OneStepNewton(linear_solver=DenseLU(throw=True), tags=frozenset()))


class _ManifoldDeviation(AbstractObservable):
    """Test-local observable ``|y - sin x|``, the distance from the leading-order manifold ``y = sin x``."""

    name: ClassVar[str] = "manifold_deviation"
    units: ClassVar[str] = "1"

    def __call__(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, ""]:
        """Return ``|y - sin x|``."""
        return jnp.abs(s[1] - jnp.sin(s[0]))


RECORDER = SnapshotRecorder((_ManifoldDeviation(),), every=1)


def _initial_state() -> jax.Array:
    """Return the well-prepared start ``(x0, sin x0)`` with ``x0 = pi/2``."""
    return jnp.asarray([X0, math.sin(X0)], jnp.float64)


@functools.cache
def _runner(stepper: AbstractTimeStepper[Any, Any], n: int) -> Any:
    """Return a jitted ``eps -> (final state, deviation per step)`` for ``n`` steps of ``dt = T/n`` (eps traced)."""

    @jax.jit
    def run(eps: jax.Array) -> tuple[jax.Array, jax.Array]:
        s_final, (dev,) = integrate(
            MODEL,
            stepper,
            _initial_state(),
            t0=0.0,
            dt=jnp.asarray(T_FINAL / n, jnp.float64),
            n_snapshots=n,
            recorder=RECORDER,
            params={"eps": eps},
            checkpoint_inner=False,
        )
        return s_final, dev

    return run


@functools.cache
def _imex_run(eps: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ARS(2,2,2) final state and the deviations ``|y_k - sin x_k|``, ``k = 0..n``."""
    s_final, dev = _runner(IMEX, n)(jnp.asarray(eps, jnp.float64))
    dev0 = float(jnp.abs(_initial_state()[1] - jnp.sin(_initial_state()[0])))
    return np.asarray(s_final), np.concatenate([[dev0], np.asarray(dev)])


@pytest.mark.parametrize("n", MANIFOLD_N)
@pytest.mark.parametrize("eps", MANIFOLD_EPS)
def test_relaxation_to_manifold(eps: float, n: int) -> None:
    """Asymptotic preservation, part (i) (Jin 1999): every step stays within ``O(eps)`` of the slow manifold.

    Law: the slow manifold is ``y = sin x + eps (x + sin x cos x) + O(eps^2)`` and ``0 < x <= pi/2`` on
    the trajectory, so ``r = max_n |y_n - sin x_n| / eps <= pi/2 + 1/2`` uniformly in ``eps`` and ``dt``
    (the ``1/2`` covers the initial layer). Checked at all ``N + 1`` states as the plain inequality
    ``max_n |y_n - sin x_n| <= (pi/2 + 1/2) eps + roundoff_atol(n_ops = 80 N, scale = 1)`` (``N e c``
    with ``e = 5``, ``c = 16``; states of size 1). No reference key.
    """
    s_final, dev = _imex_run(eps, n)
    assert dev.shape == (n + 1,)
    assert np.all(np.isfinite(dev)), f"non-finite deviation at eps={eps}, N={n}"
    assert np.all(np.isfinite(s_final)), f"non-finite final state at eps={eps}, N={n}"
    atol = roundoff_atol(n * EVALS_PER_STEP * MODEL.ops_per_step(), 1.0, DTYPE)
    worst = float(np.max(dev))
    r = worst / eps
    assert worst <= MANIFOLD_BOUND * eps + atol, (
        f"eps={eps}, N={n}: max |y - sin x| = {worst:.3e} (r = {r:.4f}) > "
        f"(pi/2 + 1/2) eps + atol = {MANIFOLD_BOUND * eps:.3e} + {atol:.3e}"
    )


@pytest.mark.parametrize("eps", LIMIT_EPS)
def test_limit_order(eps: float) -> None:
    """Asymptotic preservation, part (ii) (Pareschi and Russo 2005): order 2 on the reduced equation as eps -> 0.

    Law: ARS(2,2,2) is globally stiffly accurate, so as ``eps -> 0`` it reduces to an order-2 scheme for
    ``x' = -sin x``. Error ``|x_N - x_lim(1)|`` with ``x_lim(t) = 2 arctan(tan(x0/2) e^{-t})``
    (``StiffRelaxation.limit_solution``) at ``N = 16 .. 256``; ``expected = 2``,
    ``reference_abs = pi/2``, ``n_ops_hint = 256 * 5 * 16 = 20480`` (floor 3.6e-9). The full-system
    solution differs from the limit by ``O(eps) <= 1e-10``. No reference key.
    """
    x_lim = float(MODEL.limit_solution(X0, T_FINAL))
    errs = [abs(float(_imex_run(eps, n)[0][0]) - x_lim) for n in LIMIT_N]
    assert_convergence_order(
        [T_FINAL / n for n in LIMIT_N],
        errs,
        expected=LIMIT_ORDER,
        reference_abs=math.pi / 2,
        label=f"ARS(2,2,2) eps->0 limit order, eps={eps}",
        dtype=DTYPE,
        n_ops_hint=max(LIMIT_N) * EVALS_PER_STEP * MODEL.ops_per_step(),
    )


def test_explicit_scheme_fails_stiff_limit() -> None:
    """Negative control: an explicit scheme is unstable at ``dt >> eps`` (absolute stability of RK2).

    Law: the relaxation eigenvalue is ``-1/eps``; explicit midpoint is stable only for
    ``|1 + z + z^2/2| <= 1``, i.e. ``dt <= 2 eps``. At ``eps = 1e-6``, ``N = 64`` (``dt = 1.6e4 eps``)
    ``RK2`` returns a non-finite state (asserted with ``jnp.isfinite``), while ARS(2,2,2) at the same
    ``dt`` stays on the manifold (``test_relaxation_to_manifold``). No reference key.
    """
    s_final, _ = _runner(RK2(), CONTROL_N)(jnp.asarray(CONTROL_EPS, jnp.float64))
    assert not bool(jnp.all(jnp.isfinite(s_final))), f"RK2 stayed finite at dt = 1.6e4 eps: {s_final}"

"""POD-Galerkin verification: full basis reproduces the full-order model; truncation error bound (P12-C02).

(a) Full basis reproduces full order. If ``V`` is square and ``W``-orthonormal, ``V V^T W = I``, so ``V a(t)`` and
``u(t)`` satisfy the same discrete recursion (Holmes, Lumley, Berkooz and Rowley 2012, ch. 3). Problem: the
nonlinear row ``fv1d.burgers.rusanov.pc.ssprk3`` on 32 periodic cells, ``u0 = 0.5 + 0.3 sin(2 pi x) + 0.1 cos(6 pi x
+ 1)``, ``dt = 0.5 max_stable_dt(u0)``, 50 SSPRK3 steps; ``V`` from ``pod_svd(normal(key(4), (32, 96)), w = h)``.

(b) Truncation error bounded by discarded energy (Kunisch and Volkwein 2001; derivation in docs/decisions/ml.md).
For a linear step map ``M`` with ``||M||_W <= 1``, the discrete Galerkin ROM ``a_{k+1} = V^T W M V a_k``, ``a_0 =
V^T W u_0``, ``P = V V^T W``, the error splits as ``e_k = (I - P) u_k + theta_k`` with ``theta_{k+1} = P M theta_k
+ P M (I - P) u_k``, ``theta_0 = 0``, so ``||theta_k||_W <= sum_{m<k} ||(I - P) u_m||_W <= sqrt(k) (sum_m ||(I - P)
u_m||_W^2)^{1/2}`` and, with the snapshots ``u_0..u_K`` as POD data, ``||e_k||_W <= (1 + sqrt(k)) sqrt(E_r)``,
``E_r = discarded_energy(pod, r)``. Problem: the linear upwind row ``fv1d.advection.rusanov.pc.ssprk3``, ``n = 64``,
``a = 1``, ``u0 = 1 + exp(-100 (x - 0.5)^2)``, Courant 0.5, ``K = 80`` steps, ``GalerkinStepMap`` of one SSPRK3
step. Preconditions: ``||M||_2 <= 1`` (uniform ``w``) at round-off and the SSPRK3 stability polynomial ``|R(c
(e^{-i theta_k} - 1))| <= 1`` for all 64 wavenumbers (equality at ``k = 0``).

Contract: docs/design/phase-12.md section 8 P12-C02. No reference key: every expected value is derived here.
Measured runtime (loaded laptop): 165 s for the file (61 tests); the two cached case builds take 21 s and
23 s, so the file is in the slow tier.

References
----------
- Holmes, P., Lumley, J. L., Berkooz, G. and Rowley, C. W. (2012). Turbulence, Coherent Structures, Dynamical
  Systems and Symmetry, 2nd ed., ch. 3. https://doi.org/10.1017/CBO9780511919701
- Kunisch, K. and Volkwein, S. (2001). Galerkin proper orthogonal decomposition methods for parabolic problems.
  Numer. Math. 90, 117-148. https://doi.org/10.1007/s002110100282
- Shu, C.-W. and Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing
  schemes. J. Comput. Phys. 77, 439-471. https://doi.org/10.1016/0021-9991(88)90177-5
"""

import functools
import math
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractObservable, SnapshotRecorder
from cfdlab.fv.cases import make_model
from cfdlab.fv.models import AdvectionRusanovPC, BurgersRusanovPC
from cfdlab.rom.galerkin import GalerkinROM, GalerkinStepMap
from cfdlab.rom.pod import discarded_energy, pod_svd, project
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = [pytest.mark.verification, pytest.mark.slow]  # file measured 165 s loaded (case builds 21-23 s)

N_A, STEPS_A = 32, 50
N_B, STEPS_B = 64, 80
RANKS_B = (4, 8, 12, 16)
FLOOR_B = 0.03  # non-vacuity floor (docs/decisions/ml.md, section 17)


class _StateObservable(AbstractObservable):
    """Test-local observable returning the state itself, so ``integrate`` stacks every step."""

    name: ClassVar[str] = "state"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return s


def _centers(n: int) -> jax.Array:
    """Cell centres ``x_i = (i + 1/2) / n`` of ``n`` uniform cells on ``[0, 1]``."""
    return (jnp.arange(n, dtype=jnp.float64) + 0.5) / n


def _trajectory(model: Any, s0: jax.Array, dt: float, steps: int) -> jax.Array:
    """Return the ``steps`` states after each SSPRK3 step (``integrate``, one snapshot per step)."""
    _, (states,) = integrate(
        model,
        SSPRK3(),
        s0,
        t0=0.0,
        dt=dt,
        n_snapshots=steps,
        recorder=SnapshotRecorder((_StateObservable(),), every=1),
        params={},
        checkpoint_inner=False,
    )
    return states


# ---------------------------------------------------------------- (a) full basis


@functools.cache
def _case_a() -> tuple[Any, GalerkinROM, jax.Array, jax.Array]:
    """FOM and full-basis ROM trajectories of the Burgers row (``u_k``, ``V a_k``, ``k = 1..50``)."""
    fom = make_model(BurgersRusanovPC, n=N_A, boundary="periodic")
    x = _centers(N_A)
    u0 = (0.5 + 0.3 * jnp.sin(2.0 * jnp.pi * x) + 0.1 * jnp.cos(6.0 * jnp.pi * x + 1.0))[:, None]
    dt = float(0.5 * fom.max_stable_dt(u0, {}))
    w = jnp.full((N_A,), 1.0 / N_A, jnp.float64)
    pod = pod_svd(jax.random.normal(jax.random.key(4), (N_A, 96), jnp.float64), w)
    rom = GalerkinROM(model=fom, basis=pod.modes, weights=pod.weights, shape=(N_A, 1))
    u = _trajectory(fom, u0, dt, STEPS_A)
    a = _trajectory(rom, project(pod, u0), dt, STEPS_A)
    lifted = jax.vmap(rom.lift)(a)
    return fom, rom, u, lifted


def test_full_basis_is_square():
    """Setup of (a): ``pod_svd`` of a ``32 x 96`` matrix keeps ``min(n, m) = 32`` modes, so ``V`` is square."""
    _, rom, u, lifted = _case_a()
    assert rom.basis.shape == (N_A, N_A)
    assert u.shape == lifted.shape == (STEPS_A, N_A, 1)


@pytest.mark.parametrize("k", range(1, STEPS_A + 1))
def test_full_basis_reproduces_fom(k):
    """Full basis reproduces full order: ``V V^T W = I`` gives ``V a_k = u_k`` at round-off for every step ``k``.

    ``n_ops = k (model.ops_per_step() + 4 n^2)`` (FOM step plus projection and lift per step); scale ``max |u_k|``.
    """
    fom, _, u, lifted = _case_a()
    n_ops = k * (fom.ops_per_step() + 4 * N_A * N_A)
    assert_array_roundoff(lifted[k - 1], u[k - 1], n_ops=n_ops, dtype="float64", label=f"C02a V a_k - u_k k={k}")


# ---------------------------------------------------------------- (b) truncation bound


@functools.cache
def _case_b() -> tuple[Any, Any, float, jax.Array, jax.Array]:
    """Upwind row on 64 cells: FOM, its SSPRK3 step map, ``dt``, ``u0`` and the 81 snapshots ``u_0..u_80``."""
    fom = make_model(AdvectionRusanovPC, n=N_B, boundary="periodic", a=1.0)
    x = _centers(N_B)
    u0 = (1.0 + jnp.exp(-100.0 * (x - 0.5) ** 2))[:, None]
    dt = float(0.5 * fom.max_stable_dt(u0, {}))
    stepper = SSPRK3()

    def step(u: jax.Array) -> jax.Array:
        return stepper.step(fom, u, None, 0.0, dt, {})[0]

    traj = _trajectory(fom, u0, dt, STEPS_B)
    snaps = jnp.concatenate([u0[None], traj], axis=0)
    return fom, step, dt, u0, snaps


def _ssprk3_r(z: np.ndarray) -> np.ndarray:
    """SSPRK3 stability polynomial ``R(z) = 1 + z + z^2 / 2 + z^3 / 6`` (Shu and Osher 1988)."""
    return 1.0 + z + z * z / 2.0 + z * z * z / 6.0


def test_step_map_is_contractive():
    """Precondition of (b): ``||M||_2 <= 1`` for the upwind SSPRK3 step (Courant 0.5, uniform ``w``).

    ``M`` from ``jax.jacfwd`` of the (linear) step; ``assert_roundoff(max(0, sigma_max - 1), scale = 1, n_ops =
    model.ops_per_step())``.
    """
    fom, step, _, u0, _ = _case_b()
    m = np.asarray(jax.jacfwd(step)(u0)).reshape(N_B, N_B)
    sigma_max = float(np.linalg.norm(m, 2))
    assert_roundoff(
        max(0.0, sigma_max - 1.0), scale=1.0, n_ops=fom.ops_per_step(), dtype="float64", label="C02b sigma_max - 1"
    )


def test_stability_polynomial_bounded():
    """Precondition of (b): the circulant upwind SSPRK3 map has eigenvalues ``R(c (e^{-i theta_k} - 1))``.

    Von Neumann: ``|R(c (e^{-i theta_k} - 1))| <= 1`` for ``theta_k = 2 pi k / 64`` at ``c = a dt / h = 0.5``, with
    equality ``R(0) = 1`` at ``k = 0``; round-off excess ``n_ops = 16`` (polynomial evaluation), scale 1.
    """
    fom, _, dt, _, _ = _case_b()
    c = dt / fom.scheme.h
    assert_roundoff(abs(c - 0.5), scale=0.5, n_ops=4, dtype="float64", label="C02b Courant number")
    theta = 2.0 * np.pi * np.arange(N_B) / N_B
    g = np.abs(_ssprk3_r(c * (np.exp(-1j * theta) - 1.0)))
    assert float(g[0]) == 1.0
    assert_roundoff(max(0.0, float(np.max(g)) - 1.0), scale=1.0, n_ops=16, dtype="float64", label="C02b max |R| - 1")


@functools.cache
def _errors_b(r: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``e_k = ||V a_k - u_k||_W``, the bound ``(1 + sqrt(k)) sqrt(E_r)`` (``k = 0..80``) and ``E_r``."""
    _, step, _, u0, snaps = _case_b()
    w = jnp.full((N_B,), 1.0 / N_B, jnp.float64)
    x = snaps.reshape(STEPS_B + 1, N_B).T
    pod = pod_svd(x, w)
    e_r = float(discarded_energy(pod, r))
    gm = GalerkinStepMap(step=step, basis=pod.modes[:, :r], weights=pod.weights, shape=(N_B, 1))

    @jax.jit
    def run(a0: jax.Array) -> jax.Array:
        def body(a: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            a1 = gm(a)
            return a1, a1

        _, traj = jax.lax.scan(body, a0, None, length=STEPS_B)
        return jnp.concatenate([a0[None], traj], axis=0)

    a = run(project(pod, u0, r))
    lifted = np.asarray(a @ pod.modes[:, :r].T)
    diff = lifted - np.asarray(x).T
    err = np.sqrt(np.sum(np.asarray(w)[None, :] * diff * diff, axis=1))
    bound = (1.0 + np.sqrt(np.arange(STEPS_B + 1))) * math.sqrt(e_r)
    return err, bound, e_r


@pytest.mark.parametrize("r", RANKS_B)
def test_truncation_error_bounded(r):
    """Discrete Galerkin bound ``||e_k||_W <= (1 + sqrt(k)) sqrt(E_r)`` for every ``k <= 80`` (Kunisch-Volkwein).

    Sign condition per step, ``assert_positive(bound_k - e_k, scale = bound_k)``.
    """
    err, bound, e_r = _errors_b(r)
    assert e_r > 0.0
    for k in range(STEPS_B + 1):
        assert_positive(bound[k] - err[k], scale=float(bound[k]), label=f"C02b bound - e_k r={r} k={k}")


@pytest.mark.parametrize("r", RANKS_B)
def test_truncation_bound_not_vacuous(r):
    """Non-vacuity control: ``max_k e_k / bound_k >= 0.03`` (the bound is within a factor 35 of the error).

    ``assert_positive(max_k e_k / bound - 0.03, scale = 1)`` (docs/decisions/ml.md, section 17), with the maximum
    over the ROM steps ``k = 1..80`` as in the prototype (section 8 measured 0.112, 0.064, 0.107, 0.152); at ``k =
    0`` the error is the projection error ``||(I - P) u_0||_W`` alone, logged in the label.
    """
    err, bound, _ = _errors_b(r)
    q = err / bound
    ratio = float(np.max(q[1:]))
    label = f"C02b max_k>=1 e_k / bound - 0.03 r={r} (ratio {ratio:.4g}, k=0 ratio {float(q[0]):.4g})"
    assert_positive(ratio - FLOOR_B, scale=1.0, label=label)

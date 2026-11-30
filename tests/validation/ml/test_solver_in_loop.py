"""Solver in the loop: a trained flux closure beats the coarse Burgers solver on held-out ICs (criterion P12-C07).

Law (empirical, pre-registered; Um et al. 2020, doi:10.48550/arXiv.2007.00016): a closure trained through the
differentiable coarse solver reduces the coarse solver's trajectory error on unseen initial conditions. Contract
docs/design/phase-12.md section 8 P12-C07 (revision 2, ruling 1 of section 17) and amendment 9.

Configuration (fixed by the contract): coarse ``fv1d.burgers.rusanov.pc.ssprk3`` on 32 periodic cells, fine
``fv1d.burgers.hll.weno5js.ssprk3`` on 128 cells (ratio 4), ``dt_c = 0.25 / 32``, fine step ``dt_c / 4``, both SSPRK3;
training ICs ``smooth_periodic_ic(key(10 + i), 128)`` for ``i = 0..15`` restricted over 32 coarse steps;
``FluxClosure(16, 5, h = 1 / 32, key(0), out_scale = 0.01)``; ``train_solver_in_loop(unroll = 4, stride = 2,
n_steps = 2000)``. Held out: keys ``100..107``, 32 coarse steps. Error per IC: ``e = ||U - U_ref||_F / ||U_ref -
mean(U_ref)||_F`` over steps 1..32, ``U_ref`` the restricted fine trajectory, ``U`` the coarse rollout (``e_base``)
or the corrected rollout (``e_corr``) from the restricted IC, both advanced by ``cfdlab.time.integrate``.

Assertion per held-out IC: ``assert_positive([e_base - e_corr], scale = e_base)``. The mean ratio ``mean(e_corr /
e_base)`` (prototype 0.050) and the final training loss (prototype 4.4e-6) are logged metrics, not asserted.

Tier: validation, slow (training is minutes on a loaded laptop; runtime in the step 18 commit message).
"""

import time
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import AbstractObservable, SnapshotRecorder
from cfdlab.fv.cases import make_model
from cfdlab.fv.models import BurgersHLLWENO5JS, BurgersRusanovPC
from cfdlab.ml.closures import CorrectedStepper, FluxClosure, coarse_trajectories, train_solver_in_loop
from cfdlab.testing.tolerances import assert_positive
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = [pytest.mark.validation, pytest.mark.slow]

N_COARSE = 32
RATIO = 4
DT_C = 0.25 / N_COARSE
TRAIN_KEYS = tuple(10 + i for i in range(16))
HELD_OUT_KEYS = tuple(range(100, 108))
TRAIN_STEPS = 32  # coarse steps per training trajectory (33 snapshots)
HORIZON = 32  # coarse steps per held-out trajectory
UNROLL, STRIDE, ADAM_STEPS = 4, 2, 2000


class _StateObservable(AbstractObservable):
    """Test-local observable returning the state itself, so ``integrate`` stacks every step."""

    name: ClassVar[str] = "state"
    units: ClassVar[str] = "1"

    def __call__(self, s: Any, t: Any, params: Any) -> Any:
        return s


def _coarse():
    return make_model(BurgersRusanovPC, n=N_COARSE, boundary="periodic")


def _fine():
    return make_model(BurgersHLLWENO5JS, n=N_COARSE * RATIO, boundary="periodic")


@eqx.filter_jit
def _rollouts(model: Any, stepper: Any, u0: jax.Array, n_steps: int) -> jax.Array:
    """Return ``(b, n_steps, n)`` states after steps 1..n_steps of ``integrate`` from each row of ``u0``."""
    rec = SnapshotRecorder(observables=(_StateObservable(),), every=1)

    def one(u: jax.Array) -> jax.Array:
        _, (snaps,) = integrate(
            model, stepper, u[:, None], t0=0.0, dt=DT_C, n_snapshots=n_steps, recorder=rec, params={}
        )
        return snaps[:, :, 0]

    return jax.vmap(one)(u0)


def _relative_errors(pred: jax.Array, ref: jax.Array) -> np.ndarray:
    """Return ``||U - U_ref||_F / ||U_ref - mean(U_ref)||_F`` per trajectory (steps 1..H)."""
    num = jnp.sqrt(jnp.sum((pred - ref) ** 2, axis=(1, 2)))
    den = jnp.sqrt(jnp.sum((ref - jnp.mean(ref, axis=(1, 2), keepdims=True)) ** 2, axis=(1, 2)))
    return np.asarray(num / den)


@pytest.fixture(scope="module")
def trained() -> tuple[FluxClosure, np.ndarray]:
    """Train the contract closure once per module (fixed keys, data and step count)."""
    t0 = time.perf_counter()
    data = coarse_trajectories(
        _fine(),
        [jax.random.key(k) for k in TRAIN_KEYS],
        n_coarse=N_COARSE,
        ratio=RATIO,
        dt_coarse=DT_C,
        n_steps=TRAIN_STEPS,
    )
    data.block_until_ready()
    t1 = time.perf_counter()
    closure0 = FluxClosure(16, 5, 1.0 / N_COARSE, key=jax.random.key(0), out_scale=0.01)
    closure, hist = train_solver_in_loop(
        _coarse(), SSPRK3(), closure0, data, dt=DT_C, unroll=UNROLL, stride=STRIDE, n_steps=ADAM_STEPS
    )
    h = np.asarray(hist)
    t2 = time.perf_counter()
    print(f"\nC07 data {t1 - t0:.1f} s, training {t2 - t1:.1f} s")
    print("C07 loss every 250 steps:", " ".join(f"{v:.3e}" for v in h[::250]), f"last {h[-1]:.3e}")
    return closure, h


@pytest.fixture(scope="module")
def errors(trained: tuple[FluxClosure, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(e_base, e_corr)`` over the 8 held-out ICs."""
    closure, _ = trained
    ref_full = coarse_trajectories(
        _fine(),
        [jax.random.key(k) for k in HELD_OUT_KEYS],
        n_coarse=N_COARSE,
        ratio=RATIO,
        dt_coarse=DT_C,
        n_steps=HORIZON,
    )
    u0, ref = ref_full[:, 0], ref_full[:, 1:]
    model = _coarse()
    e_base = _relative_errors(_rollouts(model, SSPRK3(), u0, HORIZON), ref)
    e_corr = _relative_errors(_rollouts(model, CorrectedStepper(SSPRK3(), closure), u0, HORIZON), ref)
    ratio = e_corr / e_base
    print("\nC07 e_base:", " ".join(f"{v:.4f}" for v in e_base))
    print("C07 e_corr:", " ".join(f"{v:.4f}" for v in e_corr))
    print(f"C07 ratio mean {ratio.mean():.4f} max {ratio.max():.4f}")
    return e_base, e_corr


@pytest.mark.parametrize("ic", range(len(HELD_OUT_KEYS)), ids=[f"key{k}" for k in HELD_OUT_KEYS])
def test_corrected_beats_coarse(ic: int, errors: tuple[np.ndarray, np.ndarray], trained: Any, record_property: Any):
    """Solver in the loop (Um et al. 2020): the corrected coarse error on a held-out IC is below the coarse error."""
    e_base, e_corr = errors
    hist = trained[1]
    record_property("e_base", float(e_base[ic]))
    record_property("e_corr", float(e_corr[ic]))
    record_property("ratio_mean", float(np.mean(e_corr / e_base)))
    record_property("final_loss", float(hist[-1]))
    assert_positive(
        [float(e_base[ic] - e_corr[ic])], scale=float(e_base[ic]), label=f"solver_in_loop.key{HELD_OUT_KEYS[ic]}"
    )

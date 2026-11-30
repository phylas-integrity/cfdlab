"""Emulator rollout stability: finite states, energy band and exact mass over a fixed horizon (criterion P12-C08).

Laws checked: boundedness of the learned emulator's rollout (finite states), its fluctuation energy (contract section
2.2) no further from the restricted fine solution than the uncorrected coarse solver's (band computed in the test,
factor 1), and discrete conservation of the cell mean by a flux-form scheme with a telescoping correction (LeVeque
2002, section 4.1, doi:10.1017/CBO9780511791253). Contract docs/design/phase-12.md section 8 P12-C08 (revision 2,
ruling 2 of section 17; Q5) and amendment 9.

Emulator: the P12-C07 ``CorrectedStepper`` trained in this file by the same call (coarse
``fv1d.burgers.rusanov.pc.ssprk3`` on 32 cells, fine ``fv1d.burgers.hll.weno5js.ssprk3`` on 128 cells, ``dt_c = 0.25
/ 32``, training keys ``10..25`` over 32 steps, ``FluxClosure(16, 5, h = 1 / 32, key(0), out_scale = 0.01)``,
``train_solver_in_loop(unroll = 4, stride = 2, n_steps = 2000)``), rolled out by ``cfdlab.time.integrate`` for ``H =
64`` coarse steps from the 8 held-out ICs (keys ``100..107``).

Assertions per IC and step ``1 <= n <= H``: (i) every entry finite (exact); (ii) ``assert_within_band(E_corr(t_n),
ref = E_ref(t_n), band = abs(E_coarse(t_n) - E_ref(t_n)), band_kind = "proposed")``; (iii) ``assert_roundoff(max_n
abs(mean(u_n) - mean(u_0)), scale = max abs(u_0), n_ops = H (ops_per_step + 2 C k + 4) n)`` with ``C = 16``, ``k =
5``. Negative control: the trained closure with its ``conv2`` weight and bias negated must leave the band for at
least one IC (``pytest.raises(AssertionError)``).

Tier: invariants, slow (training is minutes on a loaded laptop; runtime in the step 19 commit message).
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
from cfdlab.ml.closures import (
    CorrectedStepper,
    FluxClosure,
    coarse_trajectories,
    fluctuation_energy,
    train_solver_in_loop,
)
from cfdlab.testing.tolerances import assert_roundoff, assert_within_band
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK3

pytestmark = [pytest.mark.invariants, pytest.mark.slow]

N_COARSE = 32
RATIO = 4
H_CELL = 1.0 / N_COARSE
DT_C = 0.25 / N_COARSE
TRAIN_KEYS = tuple(10 + i for i in range(16))
HELD_OUT_KEYS = tuple(range(100, 108))
TRAIN_STEPS = 32
HORIZON = 64  # H: twice the training length, 16 times the unroll
UNROLL, STRIDE, ADAM_STEPS = 4, 2, 2000
CHANNELS, KERNEL = 16, 5
IDS = [f"key{k}" for k in HELD_OUT_KEYS]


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


def _energies(u: jax.Array) -> np.ndarray:
    """Return the fluctuation energy of every ``(b, steps, n)`` state as a ``(b, steps)`` array."""
    e = jax.vmap(jax.vmap(lambda v: fluctuation_energy(v[:, None], H_CELL)))(u)
    return np.asarray(e)


def _sign_flipped(c: FluxClosure) -> FluxClosure:
    """Return the closure with ``conv2`` weight and bias negated (the learned correction with the wrong sign)."""
    return eqx.tree_at(lambda m: (m.conv2.weight, m.conv2.bias), c, (-c.conv2.weight, -c.conv2.bias))


@pytest.fixture(scope="module")
def setup() -> dict[str, Any]:
    """Train the C07 closure once, then build the reference, coarse and corrected rollouts over ``H`` steps."""
    t0 = time.perf_counter()
    data = coarse_trajectories(
        _fine(),
        [jax.random.key(k) for k in TRAIN_KEYS],
        n_coarse=N_COARSE,
        ratio=RATIO,
        dt_coarse=DT_C,
        n_steps=TRAIN_STEPS,
    )
    closure0 = FluxClosure(CHANNELS, KERNEL, H_CELL, key=jax.random.key(0), out_scale=0.01)
    closure, hist = train_solver_in_loop(
        _coarse(), SSPRK3(), closure0, data, dt=DT_C, unroll=UNROLL, stride=STRIDE, n_steps=ADAM_STEPS
    )
    t1 = time.perf_counter()
    ref_full = coarse_trajectories(
        _fine(),
        [jax.random.key(k) for k in HELD_OUT_KEYS],
        n_coarse=N_COARSE,
        ratio=RATIO,
        dt_coarse=DT_C,
        n_steps=HORIZON,
    )
    u0 = ref_full[:, 0]
    model = _coarse()
    u_base = _rollouts(model, SSPRK3(), u0, HORIZON)
    u_corr = _rollouts(model, CorrectedStepper(SSPRK3(), closure), u0, HORIZON)
    u_flip = _rollouts(model, CorrectedStepper(SSPRK3(), _sign_flipped(closure)), u0, HORIZON)
    out = {
        "u0": u0,
        "u_corr": u_corr,
        "e_ref": _energies(ref_full[:, 1:]),
        "e_base": _energies(u_base),
        "e_corr": _energies(u_corr),
        "e_flip": _energies(u_flip),
        "final_loss": float(np.asarray(hist)[-1]),
    }
    print(
        f"\nC08 data and training {t1 - t0:.1f} s, rollouts {time.perf_counter() - t1:.1f} s, "
        f"final loss {out['final_loss']:.3e}"
    )
    for name in ("e_ref", "e_base", "e_corr", "e_flip"):
        print(
            f"C08 key100 {name} at steps 1,16,32,48,64:",
            " ".join(f"{out[name][0, j]:.4e}" for j in (0, 15, 31, 47, 63)),
        )
    margin = np.abs(out["e_base"] - out["e_ref"]) - np.abs(out["e_corr"] - out["e_ref"])
    flip = np.abs(out["e_base"] - out["e_ref"]) - np.abs(out["e_flip"] - out["e_ref"])
    print("C08 min band margin per IC:", " ".join(f"{v:.3e}" for v in margin.min(axis=1)))
    print("C08 argmin step per IC:", " ".join(str(int(v) + 1) for v in margin.argmin(axis=1)))
    print("C08 sign-flip min margin per IC:", " ".join(f"{v:.3e}" for v in flip.min(axis=1)))
    return out


@pytest.mark.parametrize("ic", range(len(HELD_OUT_KEYS)), ids=IDS)
def test_rollout_finite(ic: int, setup: dict[str, Any]):
    """Boundedness of the emulator rollout: every entry of every state over ``H = 64`` steps is finite (exact)."""
    u = np.asarray(setup["u_corr"][ic])
    assert u.shape == (HORIZON, N_COARSE)
    assert bool(np.all(np.isfinite(u)))


@pytest.mark.parametrize("ic", range(len(HELD_OUT_KEYS)), ids=IDS)
def test_rollout_energy_band(ic: int, setup: dict[str, Any], record_property: Any):
    """Energy band (contract Q5, factor 1): ``|E_corr - E_ref| <= |E_coarse - E_ref|`` at every step ``1..H``."""
    e_ref, e_base, e_corr = setup["e_ref"][ic], setup["e_base"][ic], setup["e_corr"][ic]
    record_property("max_dev_over_e_ref0", float(np.max(np.abs(e_corr - e_ref)) / e_ref[0]))
    record_property("final_loss", setup["final_loss"])
    for n in range(HORIZON):
        assert_within_band(
            float(e_corr[n]),
            ref=float(e_ref[n]),
            band=float(abs(e_base[n] - e_ref[n])),
            label=f"rollout_stability.energy.key{HELD_OUT_KEYS[ic]}.step{n + 1}",
            band_kind="proposed",
        )


@pytest.mark.parametrize("ic", range(len(HELD_OUT_KEYS)), ids=IDS)
def test_rollout_mass(ic: int, setup: dict[str, Any]):
    """Discrete conservation (LeVeque 2002, section 4.1): the cell mean is constant over ``H`` steps to round-off."""
    u0 = setup["u0"][ic]
    u = setup["u_corr"][ic]
    drift = float(jnp.max(jnp.abs(jnp.mean(u, axis=1) - jnp.mean(u0))))
    ops = HORIZON * (_coarse().ops_per_step() + 2 * CHANNELS * KERNEL + 4) * N_COARSE
    assert_roundoff(
        drift,
        scale=float(jnp.max(jnp.abs(u0))),
        n_ops=ops,
        dtype="float64",
        label=f"rollout_stability.mass.key{HELD_OUT_KEYS[ic]}",
    )


def _assert_band_all(e: np.ndarray, e_ref: np.ndarray, e_base: np.ndarray, tag: str) -> None:
    """Assert the factor-1 energy band at every IC and step (first failure raises)."""
    for ic in range(e.shape[0]):
        for n in range(e.shape[1]):
            assert_within_band(
                float(e[ic, n]),
                ref=float(e_ref[ic, n]),
                band=float(abs(e_base[ic, n] - e_ref[ic, n])),
                label=f"rollout_stability.{tag}.key{HELD_OUT_KEYS[ic]}.step{n + 1}",
                band_kind="proposed",
            )


def test_sign_flipped_closure_leaves_band(setup: dict[str, Any]):
    """Negative control (contract Q5): the closure applied with the wrong sign leaves the energy band for some IC."""
    with pytest.raises(AssertionError):
        _assert_band_all(setup["e_flip"], setup["e_ref"], setup["e_base"], "flipped")

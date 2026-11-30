"""PINN for viscous Burgers against the exact Cole-Hopf solution (criterion P12-C05).

Law: the Cole-Hopf transform ``u = -2 nu phi_x / phi`` maps viscous Burgers ``u_t + u u_x = nu u_xx`` to the heat
equation ``phi_t = nu phi_xx`` (Hopf 1950, Cole 1951); the series of docs/design/phase-12.md section 3.10 is the
exact solution for ``u0 = -sin(pi x)``, ``u(+-1, t) = 0`` (checked in tests/unit/ml/test_pinn.py). Contract
docs/design/phase-12.md section 8 P12-C05; frozen baseline in docs/decisions/ml.md (``PINN_E_BASE``, Q2).

Configuration (fixed by the contract): ``nu = 0.1 / pi``; ``MLP((2, 20, 20, 20, 1), "tanh", key(0))``;
``burgers_pinn_data(key(1), 2000, 100, 100)``; ``train_adam`` 10000 steps, ``lr = 1e-3``; then ``refine_bfgs``
``max_steps = 2000``, Optimistix step and loss tolerances ``BFGS_TOL = 1e-10``. Error: relative L2 on ``x =
linspace(-1, 1, 256)``, ``t = linspace(0, 1, 101)`` against ``burgers_cole_hopf(n_terms = 60)``.

Assertions: ``assert_positive([E_base - err], scale = E_base)`` and the training effect ``assert_positive([0.01
err_init - err], scale = err_init)`` (non-vacuity floor 0.01). ``err_init``, ``err_adam``, ``err``, the Adam loss
every 1000 steps, the final loss and the BFGS step count are logged to artifacts/test_metrics.jsonl. One training
run (module fixture) serves both tests.

References
----------
- E. Hopf, Commun. Pure Appl. Math. 3 (1950) 201-230, doi:10.1002/cpa.3160030302.
- J. D. Cole, Q. Appl. Math. 9 (1951) 225-236, doi:10.1090/qam/42889.
- M. Raissi, P. Perdikaris, G. E. Karniadakis, J. Comput. Phys. 378 (2019) 686-707, doi:10.1016/j.jcp.2018.10.045.
"""

import math
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, Float

from cfdlab.ml.layers import MLP
from cfdlab.ml.optim import refine_bfgs, train_adam
from cfdlab.ml.pinn import PINN_E_BASE, BurgersPINNData, burgers_cole_hopf, burgers_pinn_data, burgers_pinn_loss
from cfdlab.testing.tolerances import (
    _log,  # pyright: ignore[reportPrivateUsage]  # why: tolerances has no public record helper for logged-only quantities
    assert_positive,
)

pytestmark = [pytest.mark.validation, pytest.mark.slow]

NU = 0.1 / math.pi
SIZES = (2, 20, 20, 20, 1)
N_F, N_I, N_B = 2000, 100, 100
ADAM_STEPS = 10000
ADAM_LR = 1e-3
BFGS_MAX_STEPS = 2000
BFGS_TOL = 1e-10
N_TERMS = 60
TRAINING_FLOOR = 0.01  # non-vacuity control, docs/decisions/ml.md


@dataclass(frozen=True)
class TrainingRun:
    """Measured magnitudes of the one contract training run."""

    err_init: float
    err_adam: float
    err: float
    loss_final: float
    bfgs_steps: int


def _rel_l2(net: MLP, xg: Float[Array, " q"], tg: Float[Array, " q"], u_ex: Float[Array, " q"]) -> float:
    """Relative L2 error ``||u_net - u_ex|| / ||u_ex||`` over the flattened evaluation grid."""
    u_net = jax.vmap(lambda z: net(z)[0])(jnp.stack([xg, tg], axis=-1))
    return float(jnp.linalg.norm(u_net - u_ex) / jnp.linalg.norm(u_ex))


@pytest.fixture(scope="module")
def run() -> TrainingRun:
    """Train once with the contract configuration and record every measured magnitude."""
    x = jnp.linspace(-1.0, 1.0, 256)
    t = jnp.linspace(0.0, 1.0, 101)
    xx, tt = jnp.meshgrid(x, t, indexing="ij")
    xg, tg = xx.ravel(), tt.ravel()
    u_ex = burgers_cole_hopf(xg, tg, NU, N_TERMS)

    net0 = MLP(SIZES, "tanh", key=jax.random.key(0))
    data: BurgersPINNData = burgers_pinn_data(jax.random.key(1), N_F, N_I, N_B)

    def loss(net: MLP) -> Float[Array, ""]:
        return burgers_pinn_loss(net, data, NU)

    err_init = _rel_l2(net0, xg, tg, u_ex)
    t0 = time.perf_counter()
    net_adam, hist = train_adam(loss, net0, ADAM_STEPS, lr=ADAM_LR)
    t_adam = time.perf_counter() - t0
    err_adam = _rel_l2(net_adam, xg, tg, u_ex)
    t0 = time.perf_counter()
    net, n_bfgs = refine_bfgs(loss, net_adam, max_steps=BFGS_MAX_STEPS, rtol=BFGS_TOL, atol=BFGS_TOL)
    t_bfgs = time.perf_counter() - t0
    err = _rel_l2(net, xg, tg, u_ex)
    loss_final = float(loss(net))
    hist_np = np.asarray(hist)
    _log(
        {
            "kind": "p12_c05_run",
            "label": "ml.pinn.burgers",
            "err_init": err_init,
            "err_adam": err_adam,
            "err": err,
            "e_base": PINN_E_BASE,
            "loss_adam_every_1000": hist_np[::1000].tolist(),
            "loss_adam_last": float(hist_np[-1]),
            "loss_final": loss_final,
            "bfgs_steps": n_bfgs,
            "runtime_adam_s": t_adam,
            "runtime_bfgs_s": t_bfgs,
        }
    )
    return TrainingRun(err_init, err_adam, err, loss_final, n_bfgs)


def test_pinn_error_below_frozen_baseline(run: TrainingRun) -> None:
    """P12-C05: the Adam + BFGS PINN matches the exact Cole-Hopf Burgers solution below ``E_base = 1.55e-4``."""
    assert_positive([PINN_E_BASE - run.err], scale=PINN_E_BASE, label="p12_c05.err_below_e_base")


def test_pinn_training_effect(run: TrainingRun) -> None:
    """P12-C05 non-vacuity: training cuts the Cole-Hopf relative L2 error at least 100-fold from initialization."""
    assert_positive([TRAINING_FLOOR * run.err_init - run.err], scale=run.err_init, label="p12_c05.training_effect")

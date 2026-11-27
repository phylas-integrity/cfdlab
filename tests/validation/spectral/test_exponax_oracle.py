"""Spectral KS and Burgers against the Exponax 0.2.1 oracle at round-off (criterion P06-C06).

Oracle: ``exponax.stepper.KuramotoSivashinskyConservative`` and ``exponax.stepper.Burgers``
(conservative, single channel), fourth-order ETDRK (Cox and Matthews 2002) with the contour-integral
coefficients of Kassam and Trefethen (2005), default contour (16 points, radius 1), 100 steps by
``jax.lax.scan``. Ours: ``KuramotoSivashinsky1D`` and ``Burgers1D`` with ``Dealiasing("two_thirds")``
(``K = floor((N - 1)/3) = 42`` at N = 128, Orszag 1971) and ``ETDRK4(16, 1.0)``. Exponax keeps
``|k| <= fraction * (N // 2) - 1``; ``fraction = (K + 1) / (N // 2) = 43/64`` makes that exactly K, so
both codes advance the same Galerkin system and agree to round-off. Negative controls (asserted with
``pytest.raises(ToleranceError)``): an ETDRK2 oracle, our run at ``dt / 8`` and, for KS, an oracle with
cutoff ``K - 1``. The smooth Burgers solution has no energy at k = 42, so only KS checks the cutoff.

The contract is docs/design/phase-06.md, section 8 P06-C06. Exponax (MIT, APEBench,
doi:10.48550/arXiv.2411.00180) is an in-process test oracle in the dev group (docs/decisions/deps.md).
No reference-registry key is used (the oracle is computed in the test).

References
----------
- S. M. Cox, P. C. Matthews, J. Comput. Phys. 176, 430-455, 2002, doi:10.1006/jcph.2002.6995.
- A.-K. Kassam, L. N. Trefethen, SIAM J. Sci. Comput. 26, 1214-1233, 2005, doi:10.1137/S1064827502410633.
- S. A. Orszag, J. Atmos. Sci. 28, 1074, 1971, doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
- F. Koehler, S. Niedermayr, R. Westermann, N. Thuerey, APEBench, NeurIPS 2024,
  doi:10.48550/arXiv.2411.00180.
"""

import functools
import math
from typing import Any

import exponax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.spectral.cases import make_burgers1d, make_ks1d
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, to_physical, to_spectral
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff
from cfdlab.time.exponential import ETDRK4
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.validation

N = 128
K = (N - 1) // 3
FRACTION = (K + 1) / (N // 2)
STEPS = 100
N_OPS = STEPS * 4 * (4 * math.ceil(math.log2(N)) + 10)
CASES = ("ks", "burgers")
# case: (period L, dt, Burgers viscosity or None for KS)
CONFIG: dict[str, tuple[float, float, float | None]] = {"ks": (60.0, 0.05, None), "burgers": (2 * math.pi, 0.005, 0.02)}


def _u0(case: str) -> jax.Array:
    length = CONFIG[case][0]
    x = jnp.arange(N) * length / N
    if case == "ks":
        a = 2 * jnp.pi * x / length
        return jnp.cos(a) + 0.1 * jnp.cos(2 * a + 0.3) + 0.2 * jnp.sin(3 * a)
    return jnp.sin(x) + 0.5


def _oracle_stepper(case: str, order: int, fraction: float) -> Any:
    length, dt, nu = CONFIG[case]
    if nu is None:
        return exponax.stepper.KuramotoSivashinskyConservative(
            1, length, N, dt, order=order, dealiasing_fraction=fraction
        )
    return exponax.stepper.Burgers(
        1,
        length,
        N,
        dt,
        diffusivity=nu,
        conservative=True,
        single_channel=True,
        order=order,
        dealiasing_fraction=fraction,
    )


@functools.cache
def _oracle(case: str, order: int = 4, fraction: float = FRACTION) -> np.ndarray:
    """Exponax rollout of ``STEPS`` steps by ``jax.lax.scan`` on ``stepper(u[None])``."""
    stepper = _oracle_stepper(case, order, fraction)

    def body(u: jax.Array, _: Any) -> tuple[jax.Array, None]:
        return stepper(u), None

    u, _ = jax.lax.scan(body, _u0(case)[None], None, length=STEPS)
    return np.asarray(u[0])


@functools.cache
def _ours(case: str, refine: int = 1) -> np.ndarray:
    """Our rollout to T = STEPS dt with two_thirds and ETDRK4(16, 1.0) at step dt / refine."""
    length, dt, nu = CONFIG[case]
    model = make_ks1d(n=N, length=length) if nu is None else make_burgers1d(n=N, length=length, nu=nu)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    s0 = to_spectral(_u0(case), model.grid)
    recorder = SnapshotRecorder((), STEPS * refine)
    s, _ = integrate(model, stepper, s0, t0=0.0, dt=dt / refine, n_snapshots=1, recorder=recorder, params={})
    return np.asarray(to_physical(s, model.grid))


def test_oracle_kept_set_equals_two_thirds_mask():
    """Orszag 2/3 rule: Exponax keeps |k| <= fraction (N // 2) - 1 = 42 = K, the Dealiasing("two_thirds") mask."""
    g = FourierGrid(shape=(N,), lower=(0.0,), upper=(2 * math.pi,))
    cutoff = FRACTION * (N // 2) - 1
    assert cutoff == K  # the oracle rule gives the integer K exactly (43/64 * 64 = 43 in binary floating point)
    kept = exponax.spectral.low_pass_filter_mask(1, N, cutoff=K)[0]
    assert kept.shape == g.spectral_shape()
    assert int(np.sum(np.asarray(kept))) == K + 1
    assert jnp.array_equal(kept, Dealiasing("two_thirds").mask(g))
    for case in CASES:
        # why: the mask the oracle actually applies lives on its (pinned 0.2.1) integrator; no public accessor
        used = _oracle_stepper(case, 4, FRACTION)._integrator._nonlinear_fun.dealiasing_mask[0]
        assert jnp.array_equal(used, kept)


@pytest.mark.parametrize("case", CASES)
def test_matches_exponax(case):
    """Same Galerkin system and ETDRK4 (Cox and Matthews 2002; Kassam and Trefethen 2005): 100 steps agree to round-off.

    assert_array_roundoff(ours, oracle, n_ops = 100 * 4 * (4 ceil(log2 N) + 10) = 15200).
    """
    assert_array_roundoff(_ours(case), _oracle(case), n_ops=N_OPS, dtype="float64", label=f"exponax_{case}")


@pytest.mark.parametrize("case", CASES)
def test_etdrk2_oracle_differs(case):
    """Negative control: a second-order ETDRK oracle (Cox and Matthews 2002) is distinguishable from ours."""
    with pytest.raises(ToleranceError):
        assert_array_roundoff(
            _ours(case), _oracle(case, order=2), n_ops=N_OPS, dtype="float64", label=f"exponax_etdrk2_{case}"
        )


@pytest.mark.parametrize("case", CASES)
def test_refined_dt_differs(case):
    """Negative control: our own run at dt / 8 differs from the oracle, so a formula difference would be visible."""
    with pytest.raises(ToleranceError):
        assert_array_roundoff(
            _ours(case, refine=8), _oracle(case), n_ops=N_OPS, dtype="float64", label=f"exponax_dt8_{case}"
        )


def test_cutoff_minus_one_differs():
    """Negative control (Orszag 1971 cutoff): an oracle keeping |k| <= K - 1 differs from ours for KS."""
    with pytest.raises(ToleranceError):
        assert_array_roundoff(
            _ours("ks"), _oracle("ks", fraction=K / (N // 2)), n_ops=N_OPS, dtype="float64", label="exponax_cutoff_ks"
        )

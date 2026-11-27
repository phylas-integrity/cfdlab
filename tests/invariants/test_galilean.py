"""Galilean invariance of the registered incompressible rows (criterion P05-C06, ``-k incompressible``).

On a periodic domain of length ``L`` the Navier-Stokes equations are invariant under a boost by a uniform
velocity ``U``: if ``u(x, t)`` solves them, so does ``u(x - U t, t) + U``. With ``U = L / T`` the boosted solution
at ``T`` is the unboosted one plus ``U``, so ``d = max |boost(run(boost(s0, U)), -U) - run(s0)|`` vanishes in the
continuum and converges at the design order of the scheme (KICKOFF Appendix C7; contract docs/design/phase-05.md
section 6.1). ``CATALOG["galilean"]`` runs the row's refinement family ``SolverEntry.refine`` (Taylor-Green,
``nu = 0.1``, ``T = 1``, ``U = 2 pi``). Parametrized over ``registry.select(invariant="galilean",
equations="ins2d")``; the file name is shared with Phase 08 (``-k lbm``), so the functions carry
``incompressible``. No reference-registry key is used.

References
----------
- Taylor, G. I. and Green, A. E. (1937). Mechanism of the production of small eddies from large ones.
  Proc. R. Soc. Lond. A 158, 499-521. doi:10.1098/rspa.1937.0036
- Harlow, F. H. and Welch, J. E. (1965). Numerical calculation of time-dependent viscous incompressible flow
  of fluid with free surface. Physics of Fluids 8, 2182-2189. doi:10.1063/1.1761178
- Morinishi, Y., Lund, T. S., Vasilyev, O. V. and Moin, P. (1998). Fully conservative higher order finite
  difference schemes for incompressible flow. J. Comput. Phys. 143, 90-124. doi:10.1006/jcph.1998.5962
"""

import cmath
import dataclasses
import math
from typing import Any

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.core.interfaces import SnapshotRecorder, SolverEntry
from cfdlab.lbm.analysis import fourier_coefficient
from cfdlab.lbm.cases import shear_wave_state
from cfdlab.lbm.lattices import macroscopic
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel, LatticeBoltzmannStep
from cfdlab.testing.invariants import CATALOG
from cfdlab.testing.tolerances import ToleranceError, assert_convergence_order, assert_roundoff
from cfdlab.time.integrate import integrate

pytestmark = pytest.mark.invariants

ENTRIES = registry.select(invariant="galilean", equations="ins2d")
IDS = [e.metadata.key for e in ENTRIES]


@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_galilean_incompressible(entry):
    """Galilean invariance at design order 2 on the cheap family ``n = 8..64`` (KICKOFF Appendix C7).

    ``CATALOG["galilean"](entry, entry.smoke_case())``: ``assert_convergence_order(hs = 2^-k, d_k, expected = 2,
    reference_abs = 2 pi + 1, n_ops_hint = 297 ops_per_step(64^2))`` (contract: 5.080e-1, 1.305e-1, 3.291e-2,
    8.253e-3, local 1.961, 1.988, 1.996).
    """
    CATALOG["galilean"](entry, entry.smoke_case())


def test_galilean_rows_selected():
    """The selection holds exactly the MAC row (contract section 9: vorticity and collocated rows do not claim it)."""
    assert IDS == ["fd2d.ins.mac.projection"]


@pytest.mark.slow
@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_galilean_incompressible_fine(entry):
    """Galilean invariance at design order 2 on the finer family ``n = 16..128`` (KICKOFF Appendix C7).

    The same check with ``refine(k) = entry.refine(k + 1)`` (a test-local ``dataclasses.replace``; finest level
    594 RK4 steps on 128 x 128): contract 1.305e-1, 3.291e-2, 8.253e-3, 2.065e-3, local 1.988, 1.996, 1.999.
    """
    base = entry.refine
    assert base is not None
    fine = dataclasses.replace(entry, refine=lambda k: base(k + 1))
    CATALOG["galilean"](fine, fine.smoke_case())


# --- P08-C06: lattice Boltzmann Galilean defect as a velocity scaling (``-k lbm``) -------------------------------
#
# Scoped exception to the registry.select parametrize rule (contract docs/design/phase-08.md section 7,
# docs/decisions/invariants.md): ``registry.select(family="lbm")`` restricted by key to the five BGK and KBC rows,
# plus a TRT negative control. Law: the shear wave ``u_1 = A sin(k i_0)`` advected by a uniform ``U`` along ``x_0``
# is an exact Navier-Stokes solution whose boosted evolution is the unboosted one shifted by ``U t``. The second-order
# Hermite equilibrium's third moment misses ``rho u u u`` (P08-C01), adding ``O(U^2 A)`` to the viscous stress (Qian
# and Orszag 1993, doi:10.1209/0295-5075/21/3/001); with ``A = lambda / 4`` and ``U = lambda`` the defect is
# ``O(lambda^3)``. Grids ``(32, 2[, 2])`` (amendments 6 and 7: the model rejects extent 1). Measured finding, no
# claim: TRT and MRT with unequal odd and even rates add an ``O(lambda^2)`` part (contract section 10 item 6; MRT
# with ``s_q != 1/tau`` locals 2.999, 2.978, 2.913, with ``s_q = 1/tau`` 3.005, 3.001, 3.000), so neither family
# claims the ``O(u^3)`` scaling; only the TRT row is exercised here, as a negative control.

LBM_N = 32
LBM_TAU = 0.8
LBM_STEPS = LBM_N * LBM_N // 8  # T = N^2/8 = 128
LBM_LAMBDAS = (0.08, 0.04, 0.02, 0.01)
LBM_GATED_KEYS = ("lbm.d2q9.bgk", "lbm.d3q19.bgk", "lbm.d3q27.bgk", "lbm.d2q9.kbc", "lbm.d3q27.kbc")
LBM_ENTRIES: tuple[SolverEntry, ...] = tuple(
    e for e in registry.select(family="lbm") if e.metadata.key in LBM_GATED_KEYS
)
LBM_IDS = [e.metadata.key for e in LBM_ENTRIES]
LBM_DTYPE = "float64"


def _lbm_entry(key: str) -> SolverEntry:
    (entry,) = [e for e in registry.select(family="lbm") if e.metadata.key == key]
    return entry


def _lbm_mode(entry: SolverEntry, amplitude: float, boost: tuple[float, ...] | None) -> tuple[complex, int]:
    """Return ``a = fourier_coefficient(u_1)`` on the line ``i_1 (= i_2) = 0`` after ``T`` steps, and ``ops_per_node``.

    The model is the row's periodic ``(N, 2[, 2])`` factory model at ``tau = 0.8`` (TRT ``magic = 3/16``, the factory
    default); the initial state is ``shear_wave_state(lat, N, A, boost)``.
    """
    d = 2 if ".d2q9." in entry.metadata.key else 3
    model = entry.factory(shape=(LBM_N, *(2,) * (d - 1)), tau=LBM_TAU)
    assert isinstance(model, AbstractLatticeBoltzmannModel)
    f0 = shear_wave_state(model.lattice, LBM_N, amplitude, boost)
    f, _ = integrate(
        model,
        LatticeBoltzmannStep(),
        f0,
        t0=0.0,
        dt=1.0,
        n_snapshots=1,
        recorder=SnapshotRecorder((), LBM_STEPS),
        params={},
        checkpoint_inner=False,
    )
    line = f[(slice(None),) + (0,) * (d - 1)]
    _, u = macroscopic(model.lattice, jnp.asarray(line))
    return fourier_coefficient(u[:, 1]), model.collision.ops_per_node()


def _lbm_defects(entry: SolverEntry, *, transverse: bool) -> tuple[list[float], float, int]:
    """Return ``d(lambda) = |a_U exp(i k U T) - a_0|`` for ``LBM_LAMBDAS``, ``|a_0|`` at the last lambda, ops.

    ``A = lambda / 4``, ``U = lambda`` along ``x_0`` (phase shift ``k U T``), or along ``x_1`` when ``transverse``
    (no shift, ``k . U = 0``).
    """
    d = 2 if ".d2q9." in entry.metadata.key else 3
    k = 2.0 * math.pi / LBM_N
    defects: list[float] = []
    ref = 0.0
    ops = 0
    for lam in LBM_LAMBDAS:
        a0, ops = _lbm_mode(entry, lam / 4.0, None)
        boost = [0.0] * d
        boost[1 if transverse else 0] = lam
        a_u, _ = _lbm_mode(entry, lam / 4.0, tuple(boost))
        shift = 0.0 if transverse else k * lam * LBM_STEPS
        defects.append(abs(a_u * cmath.exp(1j * shift) - a0))
        ref = abs(a0)
    return defects, ref, ops


def _lbm_assert_cubic(entry: SolverEntry, record_property: Any) -> None:
    defects, ref, ops = _lbm_defects(entry, transverse=False)
    record_property("galilean_defects", defects)
    assert_convergence_order(
        list(LBM_LAMBDAS),
        defects,
        expected=3.0,
        reference_abs=ref,
        label=f"lbm_galilean_{entry.metadata.key}",
        dtype=LBM_DTYPE,
        n_ops_hint=LBM_STEPS * LBM_N * ops,
    )


def test_galilean_lbm_rows_selected():
    """The P08-C06 gate holds exactly the five BGK and KBC rows (contract section 17 ruling 4; no TRT or MRT claim)."""
    assert sorted(LBM_IDS) == sorted(LBM_GATED_KEYS)


@pytest.mark.parametrize("entry", LBM_ENTRIES, ids=LBM_IDS)
def test_galilean_lbm(entry, record_property):
    """Lattice Galilean defect ``|a_U exp(i k U T) - a_0| = O(lambda^3)`` (Qian and Orszag 1993).

    Shear wave ``A = lambda/4`` boosted by ``U = lambda`` along ``x_0``, ``lambda = 0.08 .. 0.01``, ``N = 32``,
    ``tau = 0.8``, ``T = 128``; ``assert_convergence_order(expected = 3, reference_abs = |a_0|(0.01))`` (contract
    P08-C06: BGK 1.169e-4 .. 2.272e-7, locals 3.005, 3.001, 3.000; KBC fits 3.040 and 3.078).
    """
    _lbm_assert_cubic(entry, record_property)


def test_galilean_transverse_lbm(record_property):
    """A boost along the wave's own velocity (normal to ``k``) leaves the shear mode unchanged (Galilean invariance).

    D2Q9 BGK, ``U = lambda`` along ``x_1``: with ``k . U = 0`` the mode sees no advection, so ``d = |a_U - a_0|``
    is at round-off for every lambda (``assert_roundoff(scale = |a_0|, n_ops = T N ops_per_node)``; contract
    P08-C06: measured at most 1.1e-16).
    """
    entry = _lbm_entry("lbm.d2q9.bgk")
    defects, ref, ops = _lbm_defects(entry, transverse=True)
    record_property("transverse_defects", defects)
    for lam, d in zip(LBM_LAMBDAS, defects, strict=True):
        assert_roundoff(
            d, scale=ref, n_ops=LBM_STEPS * LBM_N * ops, dtype=LBM_DTYPE, label=f"lbm_galilean_transverse_{lam}"
        )


def test_galilean_trt_quadratic_lbm(record_property):
    """Negative control: TRT with ``tau^- != tau^+`` has an extra ``O(lambda^2)`` Galilean defect (measured finding).

    D2Q9 TRT, ``Lambda = 3/16`` (``tau^- = 1.125`` at ``tau = 0.8``; Ginzburg, Verhaeghe and d'Humieres 2008,
    doi:10.4208/cicp.2008.v3.p427): contract d = 1.314e-4, 2.108e-5, 4.237e-6, 9.841e-7 (locals 2.640, 2.315, 2.106,
    fit 2.350), so the order-3 assertion of ``test_galilean_lbm`` raises ``ToleranceError``. No ``O(u^3)`` claim is
    made for TRT or MRT.
    """
    with pytest.raises(ToleranceError):
        _lbm_assert_cubic(_lbm_entry("lbm.d2q9.trt"), record_property)

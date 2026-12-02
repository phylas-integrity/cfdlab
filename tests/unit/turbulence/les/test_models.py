"""cfdlab.turbulence.les.models and .cases: the three spectral LES rows (design sections 3.7, 4, 7 and 8, P10-C06 part).

Laws checked. Eddy-viscosity closure ``u_t = P_L(u x omega) + nu Lap u + P_L M div(2 nu_t S)`` (Smagorinsky 1963;
Pope 2000 section 13.4) against an independent NumPy assembly; the SGS term is a Fourier divergence, so it has no
``k = 0`` mode and the mean momentum is conserved (``CATALOG["conservation"]`` by key, the section 7.3 home); the
coefficient limits ``C_s = 0`` and ``C_w = 0`` recover the base ``RotationalNS3D`` (``CATALOG["limits"]`` by key,
``LimitSpec.params_override`` of amendment 1); SGS dissipation ``<2 nu_t S:S> >= 0``; the Galerkin energy identity
``<u, F_LES(u)> = <u, F_base(u)> - <2 nu_t S:S>`` through ``energy_rate`` (amendment 9: grid from ``model.base``); the
dynamic coefficient ``<LM> / <MM>`` (Germano et al. 1991, Lilly 1992) positive on the smoke run (amendment 18); an
``N = 16``, ``T = 0.5`` Taylor-Green wiring run per row (finite, energy decreasing); registry identity, smoke cases
and the TESTING_STANDARDS checklist (float32 stays float32, jit equals eager, vmap, ValueError rules, int config,
gradients, no retracing).
"""

import math
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.core.interfaces import Case
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.fourier import to_physical, to_spectral
from cfdlab.spectral.ns3d import RotationalNS3D
from cfdlab.testing.invariants import CATALOG, LimitModel, run_case
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.time.exponential import ETDRK4
from cfdlab.turbulence.diagnostics import energy_rate, kinetic_energy
from cfdlab.turbulence.les.base import strain_rate, velocity_gradient
from cfdlab.turbulence.les.cases import LES_ROWS, make_les, tgv_les_run
from cfdlab.turbulence.les.dynamic import DynamicSmagorinsky
from cfdlab.turbulence.les.models import WALELES3D, AbstractSpectralLES, DynamicLES3D, SmagorinskyLES3D
from cfdlab.turbulence.les.smagorinsky import SmagorinskyCoefficients
from cfdlab.turbulence.les.wale import WALECoefficients

pytestmark = pytest.mark.unit

SMAG, WALE_KEY, DYN = "les3d.smagorinsky.etdrk4", "les3d.wale.etdrk4", "les3d.dynamic.etdrk4"
POPE = "10.1017/CBO9780511840531"
ROWS = [
    (SMAG, SmagorinskyLES3D, "smagorinsky", ("10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2", POPE)),
    (WALE_KEY, WALELES3D, "wale", ("10.1023/A:1009995426001", POPE)),
    (DYN, DynamicLES3D, "dynamic", ("10.1063/1.857955", "10.1063/1.858280")),
]
IDS = [r[0] for r in ROWS]
COEF_IDS = [SMAG, WALE_KEY]
LES_AD = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
CLAIMS = {SMAG: frozenset({"conservation", "limits"}), WALE_KEY: frozenset({"conservation", "limits"})}
CLAIMS[DYN] = frozenset({"conservation"})
SMOKE_BUDGET_S = 10.0  # KICKOFF D1 time budget, not a tolerance
MEAN = (0.3, -0.2, 0.1)
N_OPS_COEFF = 200 * math.ceil(math.log2(16**3))  # Lilly ratio on N = 16: about 20 FFT passes, products, sums
SMOKE_SHAPE = {SMAG: (8, 8, 8), WALE_KEY: (8, 8, 8), DYN: (16, 16, 16)}  # amendment 18: the dynamic case is N = 16


def _case(key):
    return registry.get(key).smoke_case()


def _model(key) -> AbstractSpectralLES:
    model = _case(key).model
    assert isinstance(model, AbstractSpectralLES)
    return model


def _sgs(model, s, params):
    """SGS tendency ``explicit_rhs - base.explicit_rhs`` (the added ``P_L M div(2 nu_t S)``)."""
    return model.explicit_rhs(s, 0.0, params) - model.base.explicit_rhs(s, 0.0, params)


def _numpy_sgs(model, s, params) -> np.ndarray:
    """Independent float64 NumPy assembly of ``P_L M div(2 nu_t S)`` for a pointwise closure (Pope 2000 13.4)."""
    grid = model.base.grid
    n = grid.shape
    sh = np.asarray(s) * np.asarray(model.base.dealias.mask(grid))
    ks, kf = [], []  # derivative symbols (Nyquist zeroed) and full wavenumbers (Leray projection)
    for d, nd in enumerate(n):
        m = np.fft.rfftfreq(nd, 1.0 / nd) if d == 2 else np.fft.fftfreq(nd, 1.0 / nd)
        k = 2 * np.pi * m / grid.lengths()[d]
        shp = [1, 1, 1]
        shp[d] = -1
        ks.append(np.where(np.abs(m) == nd // 2, 0.0, k).reshape(shp))
        kf.append(k.reshape(shp))
    ax = (-3, -2, -1)
    g = np.stack([np.stack([np.fft.irfftn(1j * ks[j] * sh[i], s=n, axes=ax) for j in range(3)]) for i in range(3)])
    nu_t = np.asarray(model.eddy_viscosity(s, params))
    if isinstance(model, SmagorinskyLES3D):
        st = (g + np.swapaxes(g, 0, 1)) / 2
        c = float(params["coeffs"].c_s) * model.delta
        assert nu_t.shape == n
        nu_np = c * c * np.sqrt(2 * np.sum(st * st, axis=(0, 1)))
        assert_array_roundoff(nu_t, nu_np, n_ops=24, dtype="float64", label="les_numpy_nu_t")
    st = (g + np.swapaxes(g, 0, 1)) / 2
    tau = np.fft.rfftn(2 * nu_t[None, None] * st, axes=(-3, -2, -1))
    div = np.stack([sum(1j * ks[j] * tau[i, j] for j in range(3)) for i in range(3)])
    div = div * np.asarray(model.base.dealias.mask(grid))
    kfull = [np.broadcast_to(k, div.shape[1:]) for k in kf]
    k2 = sum(k * k for k in kfull)
    kdot = sum(kfull[d] * div[d] for d in range(3))
    q = np.where(k2 > 0, kdot / np.where(k2 > 0, k2, 1.0), 0.0)
    return div - np.stack([kfull[d] * q for d in range(3)])


def test_les_rows_are_the_expected_set():
    """Section 8: the family 'les' rows are exactly the three keys, in order, and are ``LES_ROWS``."""
    les = registry.select(family="les")
    assert registry.keys(les) == tuple(IDS)
    assert les == LES_ROWS


@pytest.mark.parametrize(("key", "cls", "kind", "refs"), ROWS, ids=IDS)
def test_les_row_metadata(key, cls, kind, refs):
    """Identity rule and section 4: les/les3d, orders (None, ETDRK4 4), claims, AD modes, float64, DOIs, factory."""
    entry = registry.get(key)
    m = entry.metadata
    assert m is cls.metadata
    assert (m.key, m.family, m.equations) == (key, "les", "les3d")
    assert (m.space_order, m.time_order) == (None, 4)
    assert m.invariants == CLAIMS[key]
    assert m.invariants <= set(CATALOG)
    assert m.ad_modes == LES_AD
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.references == refs
    assert m.gpl_oracles == ()
    assert entry.refine is None
    assert type(entry.factory()) is cls
    assert type(make_les(kind, 8, 0.05, "two_thirds")) is cls


@pytest.mark.parametrize(("key", "cls", "kind", "refs"), ROWS, ids=IDS)
def test_les_smoke_case(key, cls, kind, refs):
    """Section 4 smoke case: N 8, nu 0.05, two_thirds, R3(7, 2, 2, mean), ETDRK4(16, 1), dt 0.02, 4 steps (timed).

    Coefficients come from the case parameters (amendments 5, 6): ``C_s = 0.17`` (conventional, unverified) and
    ``C_w = 0.5`` (Nicoud and Ducros 1999 section 3.1); the dynamic row has none and its case is ``N = 16``,
    ``R3(0, 3, 1, mean)`` (amendment 18, pre-registered). Objective: kinetic energy.
    """
    t0 = time.perf_counter()
    case = _case(key)
    final = run_case(case)
    value = case.objective(final)
    value.block_until_ready()
    elapsed = time.perf_counter() - t0
    print(f"{key}: smoke {elapsed:.2f} s, E0 {float(case.objective(case.state0)):.6g}, E4 {float(value):.6g}")
    # timings on the loaded laptop are informational (brief, Phase 10); the SMOKE_BUDGET_S rule is judged at step B
    print(f"{key}: smoke budget {SMOKE_BUDGET_S} s (step B, idle)")
    model = case.model
    assert type(model) is cls
    assert isinstance(model.base, RotationalNS3D)
    assert (model.base.grid.shape, model.base.nu, model.base.dealias.rule) == (SMOKE_SHAPE[key], 0.05, "two_thirds")
    assert isinstance(case.stepper, ETDRK4)
    assert (case.stepper.n_points, case.stepper.radius) == (16, 1.0)
    assert (case.dt, case.n_steps) == (0.02, 4)
    assert case.state0.dtype == jnp.complex128
    totals = np.asarray(model.conserved_totals(case.state0))
    n_ops = math.prod(SMOKE_SHAPE[key])
    assert_array_roundoff(totals, np.asarray(MEAN), n_ops=n_ops, dtype="float64", label=f"{key}:smoke_mean")
    if key == SMAG:
        assert isinstance(case.params["coeffs"], SmagorinskyCoefficients)
        assert float(case.params["coeffs"].c_s) == 0.17
    elif key == WALE_KEY:
        assert isinstance(case.params["coeffs"], WALECoefficients)
        assert float(case.params["coeffs"].C_w) == 0.5
    else:
        assert "coeffs" not in case.params
    assert float(case.objective(case.state0)) == float(kinetic_energy(case.state0, model.base.grid))
    assert bool(jnp.isfinite(value))
    assert float(value) < float(case.objective(case.state0))


@pytest.mark.parametrize("key", IDS)
def test_undeclared_mode_raises(key):
    """Section 6: vjp_implicit is not declared by the LES rows and require_ad_mode refuses it."""
    with pytest.raises(ValueError, match="not declared"):
        require_ad_mode(registry.get(key), "vjp_implicit")


@pytest.mark.parametrize("key", IDS)
def test_conservation_by_key(key):
    """Mean momentum conservation (``CATALOG["conservation"]``, section 7.3 home): no k = 0 mode in the SGS term."""
    entry = registry.get(key)
    CATALOG["conservation"](entry, entry.smoke_case())


@pytest.mark.parametrize("key", COEF_IDS)
def test_limits_by_key(key):
    """Coefficient limit ``C -> 0`` (``CATALOG["limits"]``, amendment 1): the row reduces to ``RotationalNS3D``."""
    entry = registry.get(key)
    case = entry.smoke_case()
    model = case.model
    assert isinstance(model, LimitModel)
    (spec,) = model.limits()
    assert type(spec.reduced.model) is RotationalNS3D
    assert spec.reduced.model == model.base
    assert spec.n_ops == model.base.ops_per_step()
    CATALOG["limits"](entry, case)


@pytest.mark.parametrize("key", COEF_IDS)
def test_limits_control_nonzero_coefficient(key):
    """Negative control: at the case coefficient (no override) the LES and base runs differ (ToleranceError)."""
    case = _case(key)
    (spec,) = case.model.limits()
    a = run_case(case, state0=spec.state0)
    b = run_case(spec.reduced, state0=spec.state0, dt=case.dt, n_steps=case.n_steps)
    with pytest.raises(ToleranceError):
        assert_array_roundoff(
            np.asarray(a), np.asarray(b), n_ops=case.n_steps * spec.n_ops, dtype="float64", label=f"{key}:control"
        )


def test_dynamic_row_has_no_limits():
    """Section 7.1: the dynamic row has no coefficient parameter, so it claims no limits and returns none."""
    assert _model(DYN).limits() == ()


@pytest.mark.parametrize("key", COEF_IDS)
def test_sgs_tendency_matches_numpy(key):
    """``explicit_rhs - base.explicit_rhs = P_L M div(2 nu_t S)`` against a float64 NumPy assembly (Pope 2000 13.4).

    ``assert_array_roundoff`` with ``n_ops = 4 ops_per_step`` (two FFT chains of the gradient and the stress).
    """
    case = _case(key)
    model = case.model
    got = np.asarray(_sgs(model, case.state0, case.params))
    want = _numpy_sgs(model, case.state0, case.params)
    assert got.shape == want.shape == case.state0.shape
    assert_positive([float(np.max(np.abs(want)))], scale=1.0, label=f"{key}:sgs_nonzero")
    for part in (np.real, np.imag):
        assert_array_roundoff(
            part(got), part(want), n_ops=4 * model.ops_per_step(), dtype="float64", label=f"{key}:sgs_numpy"
        )


@pytest.mark.parametrize("key", IDS)
def test_sgs_dissipation_positive(key):
    """SGS dissipation ``<2 nu_t S:S> >= 0`` (eddy viscosity ``nu_t >= 0``), strictly positive on the smoke state."""
    case = _case(key)
    eps = case.model.sgs_dissipation(case.state0, case.params)
    assert eps.shape == ()
    print(f"{key}: sgs dissipation {float(eps):.6g}")
    assert_positive([float(eps)], scale=float(eps), label=f"{key}:sgs_dissipation")


@pytest.mark.parametrize("key", IDS)
def test_energy_rate_sgs_identity(key):
    """Galerkin energy identity ``<u, F_LES(u)> - <u, F_base(u)> = -<2 nu_t S:S>`` (Parseval, ``tau`` symmetric).

    ``energy_rate`` finds the grid as ``model.base.grid`` (amendment 9: the wrappers carry no ``grid``);
    ``assert_roundoff(scale = |rate_LES| + |rate_base| + eps_sgs, n_ops = 4 ops_per_step)``.
    """
    case = _case(key)
    model = case.model
    assert getattr(model, "grid", None) is None
    r_les = float(energy_rate(model, case.state0, case.params))
    r_base = float(energy_rate(model.base, case.state0, case.params))
    eps = float(model.sgs_dissipation(case.state0, case.params))
    print(f"{key}: rate_les {r_les:.6g} rate_base {r_base:.6g} eps_sgs {eps:.6g} defect {r_les - r_base + eps:.3e}")
    assert_roundoff(
        r_les - r_base + eps,
        scale=abs(r_les) + abs(r_base) + abs(eps),
        n_ops=4 * model.ops_per_step(),
        dtype="float64",
        label=f"{key}:energy_identity",
    )


def _lilly_ratio(dyn, s, grid) -> tuple[float, float, float]:
    """Unclipped ``<L_ij M_ij>``, ``<M_ij M_ij>`` and the operand size ``<|L_ij M_ij|>`` (Lilly 1992), public pieces."""
    hat = dyn.test_filter
    hs = hat(s, grid)
    u, hu = to_physical(s, grid), to_physical(hs, grid)

    def outer(v):
        return v[:, None] * v[None, :]

    def filt(x):
        return to_physical(hat(to_spectral(x, grid), grid), grid)

    def mag(st):
        return jnp.sqrt(2.0 * jnp.sum(st * st, axis=(0, 1)))

    ell = filt(outer(u)) - outer(hu)
    st = strain_rate(velocity_gradient(s, grid))
    sth = strain_rate(velocity_gradient(hs, grid))
    m = 2.0 * dyn.width**2 * (filt(mag(st)[None, None] * st) - dyn.ratio**2 * (mag(sth)[None, None] * sth))
    lm = jnp.mean(jnp.sum(ell * m, axis=(0, 1)))
    return (
        float(lm),
        float(jnp.mean(jnp.sum(m * m, axis=(0, 1)))),
        float(jnp.mean(jnp.sum(jnp.abs(ell * m), axis=(0, 1)))),
    )


def _lilly_ratios(case: Case) -> list[tuple[float, float, float]]:
    """``(ratio, coefficient, operand scale)`` at the 5 states of a dynamic smoke run (t = 0, dt, ..., 4 dt)."""
    model = case.model
    assert isinstance(model, DynamicLES3D)
    grid = model.base.grid
    dyn = DynamicSmagorinsky(model.delta)
    s, out = case.state0, []
    for _ in range(case.n_steps + 1):
        lm, mm, alm = _lilly_ratio(dyn, s, grid)
        out.append((lm / mm, float(dyn.coefficient(s, grid)), alm / mm))
        s = run_case(case, state0=s, n_steps=1)
    return out


def test_dynamic_coefficient_margin_on_smoke_run():
    """Amendment 18: Lilly's ratio ``<LM> / <MM>`` (Lilly 1992) is positive at every step of the dynamic smoke run.

    Pre-registered rule (seeds 4, 0, 1; first positive at all 5 states). Measured on seed 0: ``+1.450e-3`` at t = 0
    rising to ``+2.559e-3`` at t = 0.08, so the clip ``max(., 0)`` is inactive, ``C_s^2`` equals the ratio at
    round-off and is bounded away from the tie (``assert_positive``); the dynamic SGS term is exercised.
    """
    rows = _lilly_ratios(_case(DYN))
    ratios = [r for r, _, _ in rows]
    print(f"dynamic <LM>/<MM> over the smoke run: {ratios}; min margin {min(ratios):.6g}")
    assert len(rows) == 5
    for i, (r, c, sc) in enumerate(rows):
        assert_roundoff(c - r, scale=sc, n_ops=N_OPS_COEFF, dtype="float64", label=f"les_dynamic_coeff_step{i}")
    assert_positive(ratios, scale=max(abs(r) for r in ratios), label="les_dynamic_lm_margin")
    assert_positive([c for _, c, _ in rows], scale=max(abs(r) for r in ratios), label="les_dynamic_c_positive")


@pytest.mark.slow  # why: measured 20.3 s on the loaded laptop
def test_dynamic_old_case_clips_to_zero():
    """Amendment 15 record (documentation): the section 4 case ``N = 8``, ``R3(7, 2, 2, mean)`` clips to 0.

    Measured: ``<LM> / <MM>`` from ``-1.49e-3`` (t = 0) to ``-1.84e-3`` (t = 0.08), bounded away from the tie, and
    ``C_s^2 = 0`` bitwise at every step (Lilly 1992 clip), so on that case the dynamic row is the base model.
    """
    model = make_les("dynamic", 8, 0.05, "two_thirds")
    grid = model.base.grid
    s0 = random_velocity3d(grid, seed=7, k0=2, amp=2.0, mean=MEAN)
    stepper = ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)
    rows = _lilly_ratios(Case(model, stepper, s0, {}, 0.02, 4, lambda s: kinetic_energy(s, grid)))
    ratios = [r for r, _, _ in rows]
    print(f"old dynamic case <LM>/<MM>: {ratios}; margin to the tie {min(-r for r in ratios):.6g}")
    assert all(c == 0.0 for _, c, _ in rows)
    assert_positive([-r for r in ratios], scale=max(abs(r) for r in ratios), label="les_dynamic_old_lm_margin")


@pytest.mark.slow
@pytest.mark.parametrize(("key", "cls", "kind", "refs"), ROWS, ids=IDS)
def test_tgv_wiring_run(key, cls, kind, refs):
    """Taylor-Green wiring run (section 8, P10-C06): ``N = 16``, ``T = 0.5``, ``nu = 1/1600``, dt 0.025.

    ``tgv_les_run`` returns the resolved energy every 0.05; every value is finite and the energy decreases at every
    snapshot (viscous plus SGS dissipation, Brachet et al. 1983 initial field), ``E(0.05) < E(0) = 1/8``.
    """
    times, energy = tgv_les_run(cls, 16, 0.025, 0.5)
    assert times.shape == energy.shape == (10,)
    assert_array_roundoff(times, 0.05 * np.arange(1, 11), n_ops=20, dtype="float64", label=f"{key}:tgv_times")
    assert np.all(np.isfinite(energy))
    e = np.concatenate([[0.125], energy])
    print(f"{key}: E {e}")
    assert_positive(e[:-1] - e[1:], scale=0.125, label=f"{key}:tgv_energy_decreasing")


def test_tgv_les_run_no_model_and_short():
    """``tgv_les_run(None, ...)`` runs the base ``RotationalNS3D`` (the no-model reference of P10-C08); N 8, T 0.1."""
    times, energy = tgv_les_run(None, 8, 0.05, 0.1)
    assert times.shape == energy.shape == (2,)
    assert np.all(np.isfinite(energy))
    assert_positive([0.125 - energy[0], energy[0] - energy[1]], scale=0.125, label="tgv_none_decreasing")


@pytest.mark.parametrize("kind", ["smagorinsky", "wale", "dynamic"])
def test_make_les_float32_stays_float32(kind):
    """Dtype rule: a complex64 state gives complex64 tendencies and float32 SGS dissipation and eddy viscosity."""
    case = _case(dict(zip(["smagorinsky", "wale", "dynamic"], IDS, strict=True))[kind])
    s32 = case.state0.astype(jnp.complex64)
    params = jax.tree.map(lambda x: x.astype(jnp.float32), case.params)
    model = case.model
    assert model.explicit_rhs(s32, 0.0, params).dtype == jnp.complex64
    assert model.implicit_rhs(s32, 0.0, params).dtype == jnp.complex64
    assert model.sgs_dissipation(s32, params).dtype == jnp.float32
    assert model.eddy_viscosity(s32, params).dtype == jnp.float32


@pytest.mark.parametrize("key", IDS)
def test_jit_equals_eager_and_vmap(key):
    """``eqx.filter_jit`` equals eager bitwise-close (round-off) and ``vmap`` over two states equals the stack."""
    case = _case(key)
    model, p = case.model, case.params
    s2 = case.state0 * 0.5
    eager = model.explicit_rhs(case.state0, 0.0, p)
    jitted = eqx.filter_jit(model.explicit_rhs)(case.state0, 0.0, p)
    batch = jax.vmap(lambda s: model.explicit_rhs(s, 0.0, p))(jnp.stack([case.state0, s2]))
    want = jnp.stack([eager, model.explicit_rhs(s2, 0.0, p)])
    n_ops = 2 * model.ops_per_step()
    for part in (jnp.real, jnp.imag):
        assert_array_roundoff(part(jitted), part(eager), n_ops=n_ops, dtype="float64", label=f"{key}:jit")
        assert_array_roundoff(part(batch), part(want), n_ops=n_ops, dtype="float64", label=f"{key}:vmap")


@pytest.mark.parametrize("key", IDS)
def test_no_retracing(key):
    """A jitted tendency traces once for two different states of the same structure."""
    case = _case(key)
    model, p = case.model, case.params

    @eqx.debug.assert_max_traces(max_traces=1)
    def f(s):
        return model.explicit_rhs(s, 0.0, p)

    jf = eqx.filter_jit(f)
    jf(case.state0)
    jf(case.state0 * 0.5)
    assert eqx.debug.get_num_traces(f) == 1


@pytest.mark.parametrize(
    ("rule", "call"),
    [
        ("kind", lambda: make_les("vreman", 8, 0.05, "two_thirds")),
        ("nu", lambda: make_les("wale", 8, -0.1, "two_thirds")),
        ("coeffs", lambda: _model(SMAG).explicit_rhs(_case(SMAG).state0, 0.0, {})),
    ],
    ids=["kind", "nu", "coeffs"],
)
def test_invalid_config_raises(rule, call):
    """ValueError policy: an unknown closure kind, a negative viscosity, missing ``params['coeffs']``."""
    with pytest.raises(ValueError, match=rule):
        call()


def test_int_config_accepted():
    """Static float configuration accepts int: ``make_les(kind, 8, 1, rule)`` builds ``nu = 1.0``."""
    model = make_les("smagorinsky", 8, 1, "two_thirds")
    assert model.base.nu == 1.0
    assert isinstance(model.base.nu, float)
    assert model.delta == 2 * math.pi / 8


@pytest.mark.parametrize("key", IDS)
def test_check_grads_state(key):
    """Gradients in the state (jvp and vjp, order 1, real view) of ``J(s) = E(explicit_rhs(s))`` (finite differences).

    The dynamic row sits on the positive branch of the clip (``test_dynamic_coefficient_margin_on_smoke_run``,
    amendment 18), away from the tie, so the derivative includes the dynamic coefficient.
    """
    case = _case(key)
    model, p = case.model, case.params
    grid = model.base.grid
    s0 = case.state0

    def j(re, im):
        s = jnp.asarray(re) + 1j * jnp.asarray(im)
        return kinetic_energy(model.explicit_rhs(s, 0.0, p), grid)

    check_grads(j, (jnp.real(s0), jnp.imag(s0)), order=1, modes=("fwd", "rev"))


@pytest.mark.parametrize("key", COEF_IDS)
def test_check_grads_coefficient(key):
    """Gradient in the model coefficient ``C_s`` or ``C_w`` (jvp and vjp, order 1) of the smoke kinetic-energy rate."""
    case = _case(key)
    model, s0 = case.model, case.state0
    coeffs = case.params["coeffs"]
    make = SmagorinskyCoefficients if key == SMAG else WALECoefficients

    def j(c):
        return energy_rate(model, s0, {"coeffs": make(jnp.asarray(c))})

    check_grads(j, (jax.tree.leaves(coeffs)[0],), order=1, modes=("fwd", "rev"))

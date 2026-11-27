"""cfdlab.dem.cfd_dem.drag: drag closures beta(slip, eps, d) with F_p = beta (u_f - v_p) (contract 3.12).

Every closure is checked at hand-computed points against the textbook form of its law (written here
independently of the library's regularized form) with test-local constants (contract open question 10: the
closure coefficients are not registry values and no gate test uses them), plus the slip -> 0 Stokes limits,
the Gidaspow switch, beta >= 0, ValueError rules, int coercion, abstractness, shape, dtype, jit, vmap, AD and
retracing.
"""

import dataclasses
import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dem.cfd_dem.drag import (
    AbstractDragLaw,
    DiFelice,
    ErgunWenYu,
    SchillerNaumann,
    StokesDrag,
    VoidageStokes,
)
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive

pytestmark = pytest.mark.unit

F64 = "float64"
MU, RHO = 0.5, 2.0
# test-local closure constants (not the published values; the identities hold for any positive constants)
SN = {"c1": 0.5, "c2": 0.5}
DF = {"a": 0.5, "b": 2.0, "c": 3.0, "e": 0.5, "f": 1.0}
EWY = {"k1": 100.0, "k2": 2.0, "n_wy": 3.0, "c1": 0.5, "c2": 0.5, "eps_switch": 0.7}
N_V = 2.5

SLIP = np.asarray([[0.6, 0.0, 0.8], [0.3, -0.4, 1.2], [-0.1, 0.2, 0.05]])
EPS = np.asarray([0.5, 0.6, 0.9])
D = np.asarray([1.0, 0.5, 0.2])


def _laws() -> dict[str, AbstractDragLaw]:
    return {
        "stokes": StokesDrag(mu=MU),
        "schiller_naumann": SchillerNaumann(mu=MU, rho_f=RHO, **SN),
        "di_felice": DiFelice(mu=MU, rho_f=RHO, **DF),
        "ergun_wen_yu": ErgunWenYu(mu=MU, rho_f=RHO, **EWY),
        "voidage_stokes": VoidageStokes(mu=MU, n=N_V),
    }


def _textbook(name: str, s: np.ndarray, eps: float, d: float) -> float:
    """Force-per-slip of each law in its textbook form (nonzero slip), evaluated in plain Python."""
    w = float(np.linalg.norm(s))
    if name == "stokes":
        return 3.0 * math.pi * MU * d
    if name == "voidage_stokes":
        return 3.0 * math.pi * MU * d * eps ** (-N_V)
    if name == "schiller_naumann":
        re = RHO * w * d / MU
        return 3.0 * math.pi * MU * d * (1.0 + SN["c1"] * re ** SN["c2"])
    if name == "di_felice":
        # Di Felice 1994: F = (1/2) C_D rho_f (pi d^2 / 4) U^2 eps^(-chi), superficial U = eps |slip|
        re = eps * RHO * w * d / MU
        cd = (DF["a"] + DF["b"] / math.sqrt(re)) ** 2
        chi = DF["c"] - DF["e"] * math.exp(-((DF["f"] - math.log10(re)) ** 2) / 2.0)
        force = 0.5 * cd * RHO * (math.pi * d**2 / 4.0) * (eps * w) ** 2 * eps ** (-chi)
        return force / w
    # Gidaspow form: per-volume beta_vol, per particle beta = beta_vol V_p / (1 - eps)
    vp = math.pi * d**3 / 6.0
    if eps < EWY["eps_switch"]:
        bvol = EWY["k1"] * (1 - eps) ** 2 * MU / (eps * d**2) + EWY["k2"] * (1 - eps) * RHO * w / d
    else:
        rep = RHO * d * w / MU
        cd = 24.0 / (eps * rep) * (1.0 + EWY["c1"] * (eps * rep) ** EWY["c2"])
        bvol = 0.75 * cd * eps * (1 - eps) * RHO * w / d * eps ** (-EWY["n_wy"])
    return bvol * vp / (1.0 - eps)


@pytest.mark.parametrize("name", list(_laws()))
def test_hand_values(name):
    """Each closure equals its textbook force-per-slip (Stokes 3 pi mu d, Schiller-Naumann, Di Felice, Gidaspow)."""
    law = _laws()[name]
    beta = law.beta(jnp.asarray(SLIP), jnp.asarray(EPS), jnp.asarray(D))
    expect = [_textbook(name, SLIP[k], float(EPS[k]), float(D[k])) for k in range(3)]
    assert_array_roundoff(beta, expect, n_ops=60, dtype=F64, label=f"{name}_hand")


def test_schiller_naumann_round_numbers():
    """Schiller-Naumann at Re = rho_f |slip| d / mu = 4 with c1 = c2 = 1/2: beta = 3 pi mu d (1 + 1/2 * 2) = 3 pi."""
    law = SchillerNaumann(mu=MU, rho_f=RHO, **SN)
    beta = law.beta(jnp.asarray([[0.0, 1.0, 0.0]]), jnp.asarray([0.7]), jnp.asarray([1.0]))
    assert_array_roundoff(beta, [3.0 * math.pi], n_ops=10, dtype=F64, label="sn_round")


@pytest.mark.parametrize("name", list(_laws()))
def test_zero_slip_stokes_limits(name):
    """Zero-slip limit: each law tends to its Stokes limit (Di Felice (pi/8) b^2 mu d eps^(1-c), Wen-Yu eps^(-n_wy))."""
    law = _laws()[name]
    eps = np.asarray([0.5, 0.9])
    d = np.asarray([1.0, 0.4])
    beta = law.beta(jnp.zeros((2, 3)), jnp.asarray(eps), jnp.asarray(d))
    stokes = 3.0 * math.pi * MU * d
    vp = math.pi * d**3 / 6.0
    limits = {
        "stokes": stokes,
        "schiller_naumann": stokes,
        "voidage_stokes": stokes * eps ** (-N_V),
        "di_felice": math.pi / 8.0 * DF["b"] ** 2 * MU * d * eps ** (1.0 - DF["c"]),
        "ergun_wen_yu": np.where(
            eps < EWY["eps_switch"], vp * EWY["k1"] * (1 - eps) * MU / (eps * d**2), stokes * eps ** (-EWY["n_wy"])
        ),
    }
    assert bool(jnp.all(jnp.isfinite(beta)))
    assert_array_roundoff(beta, limits[name], n_ops=40, dtype=F64, label=f"{name}_zero_slip")


def test_di_felice_stokes_consistency():
    """Di Felice with b^2 = 24 reduces at zero slip to the voidage-corrected Stokes law 3 pi mu d eps^(1-c)."""
    df = DiFelice(mu=MU, rho_f=RHO, a=0.5, b=math.sqrt(24.0), c=3.0, e=0.5, f=1.0)
    vs = VoidageStokes(mu=MU, n=2.0)
    eps, d = jnp.asarray([0.4, 0.75]), jnp.asarray([0.3, 1.0])
    assert_array_roundoff(
        df.beta(jnp.zeros((2, 3)), eps, d), vs.beta(jnp.zeros((2, 3)), eps, d), n_ops=40, dtype=F64, label="df_vs"
    )


def test_ergun_wen_yu_switch():
    """Gidaspow switch: the Ergun branch for eps < eps_switch, the Wen-Yu branch at and above it."""
    law = ErgunWenYu(mu=MU, rho_f=RHO, **EWY)
    sw = EWY["eps_switch"]
    eps = np.asarray([sw - 1e-3, sw, sw + 1e-3])
    s = np.tile([[0.0, 0.0, 0.5]], (3, 1))
    beta = law.beta(jnp.asarray(s), jnp.asarray(eps), jnp.ones(3))
    vp = math.pi / 6.0
    ergun = vp * (EWY["k1"] * (1 - eps[0]) * MU / eps[0] + EWY["k2"] * RHO * 0.5)
    re = eps[1:] * RHO * 0.5 / MU
    wen_yu = 3.0 * math.pi * MU * (1.0 + EWY["c1"] * re ** EWY["c2"]) * eps[1:] ** (-EWY["n_wy"])
    assert_array_roundoff(beta, [ergun, *wen_yu], n_ops=40, dtype=F64, label="ewy_switch")


@pytest.mark.parametrize("name", list(_laws()))
def test_beta_positive(name):
    """The coefficient beta > 0 for random slips, eps in (0.3, 1) and d > 0 (drag opposes the slip, contract 3.12)."""
    rng = np.random.default_rng(0)
    n = 64
    s = rng.normal(size=(n, 3))
    s[:4] = 0.0
    beta = _laws()[name].beta(
        jnp.asarray(s), jnp.asarray(rng.uniform(0.3, 1.0, n)), jnp.asarray(rng.uniform(0.1, 2, n))
    )
    assert_positive(beta, scale=1.0, label=f"{name}_positive")


def _bad(cls: Any, base: dict[str, float], **change: float):
    return lambda: cls(**{**base, **change})


_SN = {"mu": MU, "rho_f": RHO, **SN}
_DF = {"mu": MU, "rho_f": RHO, **DF}
_EWY = {"mu": MU, "rho_f": RHO, **EWY}
INVALID = {
    "stokes_mu": (_bad(StokesDrag, {"mu": MU}, mu=0.0), "mu"),
    "voidage_stokes_mu": (_bad(VoidageStokes, {"mu": MU, "n": N_V}, mu=-1.0), "mu"),
    "voidage_stokes_n": (_bad(VoidageStokes, {"mu": MU, "n": N_V}, n=0.0), "n"),
    "sn_mu": (_bad(SchillerNaumann, _SN, mu=0.0), "mu"),
    "sn_rho_f": (_bad(SchillerNaumann, _SN, rho_f=0.0), "rho_f"),
    "sn_c1": (_bad(SchillerNaumann, _SN, c1=0.0), "c1"),
    "sn_c2": (_bad(SchillerNaumann, _SN, c2=-0.5), "c2"),
    "df_mu": (_bad(DiFelice, _DF, mu=0.0), "mu"),
    "df_rho_f": (_bad(DiFelice, _DF, rho_f=-1.0), "rho_f"),
    "df_a": (_bad(DiFelice, _DF, a=0.0), "a"),
    "df_b": (_bad(DiFelice, _DF, b=0.0), "b"),
    "df_c": (_bad(DiFelice, _DF, c=0.0), "c"),
    "df_e": (_bad(DiFelice, _DF, e=0.0), "e"),
    "df_f": (_bad(DiFelice, _DF, f=0.0), "f"),
    "ewy_mu": (_bad(ErgunWenYu, _EWY, mu=0.0), "mu"),
    "ewy_rho_f": (_bad(ErgunWenYu, _EWY, rho_f=0.0), "rho_f"),
    "ewy_k1": (_bad(ErgunWenYu, _EWY, k1=0.0), "k1"),
    "ewy_k2": (_bad(ErgunWenYu, _EWY, k2=0.0), "k2"),
    "ewy_n_wy": (_bad(ErgunWenYu, _EWY, n_wy=0.0), "n_wy"),
    "ewy_c1": (_bad(ErgunWenYu, _EWY, c1=0.0), "c1"),
    "ewy_c2": (_bad(ErgunWenYu, _EWY, c2=0.0), "c2"),
    "ewy_eps_switch_zero": (_bad(ErgunWenYu, _EWY, eps_switch=0.0), "eps_switch"),
    "ewy_eps_switch_one": (_bad(ErgunWenYu, _EWY, eps_switch=1.0), "eps_switch"),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Each ValueError rule of contract section 2.2 for the drag closures raises with the field named."""
    fn, match = INVALID[rule]
    with pytest.raises(ValueError, match=match):
        fn()


def test_int_config_accepted():
    """Integer static coefficients are coerced to float (beartype rejects int for float)."""
    laws = [
        StokesDrag(mu=1),
        VoidageStokes(mu=1, n=3),
        SchillerNaumann(mu=1, rho_f=2, c1=1, c2=1),
        DiFelice(mu=1, rho_f=1, a=1, b=5, c=4, e=1, f=2),
        ErgunWenYu(mu=1, rho_f=1, k1=100, k2=2, n_wy=3, c1=1, c2=1, eps_switch=0.8),
    ]
    for law in laws:
        names = [f.name for f in dataclasses.fields(law)]
        assert "mu" in names
        for name in names:
            assert isinstance(getattr(law, name), float), name


def test_abstract_drag_law_not_instantiable():
    """AbstractDragLaw declares beta abstract."""
    law_cls: Any = AbstractDragLaw  # bypass the static abstract-class check: the runtime TypeError is tested
    with pytest.raises(TypeError):
        law_cls()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("name", list(_laws()))
def test_shape_dtype_jit_vmap(name, dtype):
    """The coefficient keeps shape (cap,) and dtype (float32 stays float32); jit, vmap and eager agree."""
    law = _laws()[name]
    rng = np.random.default_rng(1)
    batch = [(rng.normal(size=(5, 3)), rng.uniform(0.4, 0.95, 5), rng.uniform(0.2, 1.0, 5)) for _ in range(3)]
    arrs = [tuple(jnp.asarray(a, dtype) for a in b) for b in batch]
    tag = str(np.dtype(dtype))
    eager = law.beta(*arrs[0])
    jitted = eqx.filter_jit(law.beta)(*arrs[0])
    vm = jax.vmap(law.beta)(*(jnp.stack(a) for a in zip(*arrs, strict=True)))
    assert eager.shape == (5,)
    assert eager.dtype == dtype
    assert jitted.dtype == dtype
    assert vm.shape == (3, 5)
    assert vm.dtype == dtype
    assert_array_roundoff(jitted, eager, n_ops=60, dtype=tag, label=f"{name}_jit_{tag}")
    for k in range(3):
        assert_array_roundoff(vm[k], law.beta(*arrs[k]), n_ops=60, dtype=tag, label=f"{name}_vmap{k}_{tag}")


@pytest.mark.parametrize("name", list(_laws()))
def test_check_grads(name):
    """Away from the Gidaspow switch and from zero slip the closures are smooth: fwd and rev pass check_grads."""
    law = _laws()[name]
    j = jnp.asarray
    check_grads(
        lambda s, e, d: law.beta(j(s), j(e), j(d)),
        (j(SLIP), j([0.5, 0.6, 0.9]), j(D)),
        order=1,
        modes=["fwd", "rev"],
    )


def test_no_retrace():
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    law = ErgunWenYu(mu=MU, rho_f=RHO, **EWY)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s, e, d):
        return law.beta(s, e, d)

    rng = np.random.default_rng(2)
    for _ in range(3):
        out = run(jnp.asarray(rng.normal(size=(4, 3))), jnp.asarray(rng.uniform(0.4, 0.9, 4)), jnp.ones(4))
        assert bool(jnp.all(jnp.isfinite(out)))

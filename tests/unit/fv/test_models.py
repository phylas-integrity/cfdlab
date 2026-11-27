"""Unit tests of `cfdlab.fv.models`, contract docs/design/phase-03.md sections 6.2 and 9.

Registered finite-volume rows: one final class per row whose concrete methods delegate to the injected
`FiniteVolume1D` (conservative update du_i/dt = -(F_{i+1/2} - F_{i-1/2})/h, LeVeque 2002 chapter 4).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.fv import models as M
from cfdlab.fv.cases import make_model
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.reconstruction.constant import PiecewiseConstant
from cfdlab.fv.reconstruction.eno import ENO
from cfdlab.fv.reconstruction.limiters import MC, Minmod, Superbee
from cfdlab.fv.reconstruction.muscl import MUSCL
from cfdlab.fv.riemann.fluxes import HLL, Roe, Rusanov
from cfdlab.fv.semidiscrete import OPS_PER_FACE, FiniteVolume1D
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

REV = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
FWD = frozenset({"jvp"})
# Contract section 9 table: class -> (key, space_order, extra invariants, AD modes).
TABLE = {
    "AdvectionRusanovPC": ("fv1d.advection.rusanov.pc.ssprk3", 1, (), REV),
    "AdvectionRusanovMUSCLMC": ("fv1d.advection.rusanov.muscl_mc.ssprk3", 2, (), FWD),
    "AdvectionRusanovENO3": ("fv1d.advection.rusanov.eno3.ssprk3", 3, (), FWD),
    "AdvectionRusanovWENO5Z": ("fv1d.advection.rusanov.weno5z.ssprk3", 5, (), REV),
    "BurgersRusanovPC": ("fv1d.burgers.rusanov.pc.ssprk3", 1, ("entropy",), REV),
    "BurgersRoeHartenMUSCLSuperbee": ("fv1d.burgers.roe_harten.muscl_superbee.ssprk3", 2, (), FWD),
    "BurgersHLLWENO5JS": ("fv1d.burgers.hll.weno5js.ssprk3", 5, (), REV),
    "EulerRusanovPC": ("fv1d.euler.rusanov.pc.ssprk3", 1, ("positivity", "entropy"), REV),
    "EulerHLLMUSCLMinmod": ("fv1d.euler.hll.muscl_minmod.ssprk3", 2, ("positivity",), FWD),
    "EulerHLLCMUSCLSuperbee": ("fv1d.euler.hllc.muscl_superbee.ssprk3", 2, ("positivity",), FWD),
    "EulerHLLCWENO5Z": ("fv1d.euler.hllc.weno5z.ssprk3", 5, (), REV),
    "EulerRoeHartenMUSCLVanLeer": ("fv1d.euler.roe_harten.muscl_vanleer.ssprk3", 2, (), REV),
}
LAW = {"advection1d": {"a": 1.0}, "burgers1d": {}, "euler1d": {"gamma": 1.4}}
GAMMA = 1.4


def _model(cls, n=16):
    return make_model(cls, n=n, boundary="periodic", **LAW[cls.metadata.equations])


def _euler_state(n, seed, dtype="float64"):
    """Random admissible Euler cell averages from rho, p in [0.5, 1.5], v in [-0.5, 0.5]."""
    rng = np.random.default_rng(seed)
    rho, v, p = rng.uniform(0.5, 1.5, n), rng.uniform(-0.5, 0.5, n), rng.uniform(0.5, 1.5, n)
    return jnp.asarray(np.stack([rho, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * v**2], axis=-1).astype(dtype))


@pytest.mark.parametrize("name", list(TABLE))
def test_row_metadata_matches_contract_table(name):
    """Registry metadata of each row equals the contract section 9 table (keys, orders, invariants, AD)."""
    cls = getattr(M, name)
    key, order, extra, modes = TABLE[name]
    m = cls.metadata
    assert (m.key, m.family, m.space_order, m.time_order) == (key, "fv", order, 3)
    assert m.equations == {"advection": "advection1d", "burgers": "burgers1d", "euler": "euler1d"}[key.split(".")[1]]
    assert m.invariants == frozenset({"conservation", "translation", *extra})
    assert m.ad_modes == modes
    assert m.dtypes_verified == frozenset({"float64"})
    assert {"10.1007/b79761", "10.1016/0021-9991(88)90177-5"} <= set(m.references)
    assert all(d.startswith("10.") for d in m.references)
    assert len(set(m.references)) == len(m.references)


def test_fv1d_models_order_and_count():
    """FV1D_MODELS lists the 12 final classes in registry (table) order; 7 reverse rows, 5 jvp-only."""
    assert [c.__name__ for c in M.FV1D_MODELS] == list(TABLE)
    assert sum(c.metadata.ad_modes == REV for c in M.FV1D_MODELS) == 7
    assert sum(c.metadata.ad_modes == FWD for c in M.FV1D_MODELS) == 5


def test_row_components_fixed():
    """Components: Roe rows carry the Harten fix, Euler rows reconstruct primitive variables, ENO3 order 3."""
    c = M.BurgersRoeHartenMUSCLSuperbee.components
    assert (c.flux, c.entropy_fix, c.variables) == (Roe, "harten", "conservative")
    assert M.EulerHLLMUSCLMinmod.components.limiter is Minmod
    assert M.EulerHLLMUSCLMinmod.components.variables == "primitive"
    assert M.AdvectionRusanovENO3.components.reconstruction_order == 3
    assert M.AdvectionRusanovPC.components.entropy_fix is None


def _scheme(law, recon, flux, variables="conservative", n=16):
    return FiniteVolume1D(
        law=law,
        reconstruction=recon,
        flux=flux,
        grid=UniformGrid(shape=(n,), lower=(0.0,), upper=(1.0,), halo=recon.halo),
        bc=GhostBC(rules=((Periodic(), Periodic()),), order=2),
        variables=variables,
    )


# Each case builds a final row class with one component differing from its RowComponents.
INVALID = {
    "law": lambda: M.AdvectionRusanovPC(scheme=_scheme(Burgers(), PiecewiseConstant(), Rusanov())),
    "reconstruction": lambda: M.AdvectionRusanovMUSCLMC(scheme=_scheme(LinearAdvection(1.0), ENO(2), Rusanov())),
    "reconstruction_order": lambda: M.AdvectionRusanovENO3(scheme=_scheme(LinearAdvection(1.0), ENO(2), Rusanov())),
    "limiter": lambda: M.AdvectionRusanovMUSCLMC(scheme=_scheme(LinearAdvection(1.0), MUSCL(Minmod()), Rusanov())),
    "flux": lambda: M.BurgersRusanovPC(scheme=_scheme(Burgers(), PiecewiseConstant(), HLL())),
    "entropy_fix": lambda: M.BurgersRoeHartenMUSCLSuperbee(scheme=_scheme(Burgers(), MUSCL(Superbee()), Roe("none"))),
    "variables": lambda: M.EulerRusanovPC(scheme=_scheme(Euler1D(GAMMA), PiecewiseConstant(), Rusanov())),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Contract section 2.3: __check_init__ rejects a scheme whose components differ from the row's."""
    with pytest.raises(ValueError, match="does not match the row components"):
        INVALID[rule]()


def test_valid_components_accepted():
    """The matching scheme builds (control for the invalid cases): MUSCL-MC advection with Rusanov."""
    m = M.AdvectionRusanovMUSCLMC(scheme=_scheme(LinearAdvection(1.0), MUSCL(MC()), Rusanov()))
    assert isinstance(m.scheme.reconstruction.limiter, MC)


@pytest.mark.parametrize("cls", M.FV1D_MODELS, ids=lambda c: c.__name__)
def test_methods_delegate_to_scheme(cls):
    """Every AbstractModel method equals the FiniteVolume1D quantity: rhs, zero implicit part, totals, ops."""
    model = _model(cls)
    s = (
        _euler_state(16, 1)
        if cls.components.law is Euler1D
        else jnp.asarray(np.random.default_rng(2).uniform(0.2, 1, (16, 1)))
    )
    ops = model.ops_per_step()
    assert ops == 3 * 17 * cls.components.law.ncomp * OPS_PER_FACE
    rhs = model.explicit_rhs(s, 0.0, {})
    assert rhs.shape == s.shape
    assert_array_roundoff(rhs, model.scheme.rhs(s, 0.0, {}), n_ops=OPS_PER_FACE, dtype="float64", label=cls.__name__)
    assert not jnp.any(model.implicit_rhs(s, 0.0, {}))
    assert model.implicit_rhs(s, 0.0, {}).shape == s.shape
    assert_array_roundoff(model.conserved_totals(s), jnp.sum(s, axis=0) / 16, n_ops=16, dtype="float64", label="totals")


def test_max_stable_dt_hand_value():
    """max_stable_dt = h / max_i max_k |lambda_k(u_i)|: Euler states (rho, v, p) = (1, 0.5, 1), (1, -1, 1)."""
    model = _model(M.EulerRusanovPC, n=2 * 8)
    u = jnp.tile(jnp.array([[1.0, 0.5, 2.625], [1.0, -1.0, 3.0]]), (8, 1))
    dt = model.max_stable_dt(u, {})
    assert dt.shape == ()
    expected = (1.0 / 16) / (1.0 + float(np.sqrt(GAMMA)))
    assert_roundoff(float(dt) - expected, scale=expected, n_ops=10, dtype="float64", label="max_stable_dt")


def test_positivity_and_entropy_hand_values():
    """Euler positive parts (rho, p); Burgers entropy eta = u^2/2: total h sum eta, scale h sum |eta|."""
    euler = _model(M.EulerRusanovPC)
    u = jnp.tile(jnp.array([[1.0, 0.5, 2.625]]), (16, 1))
    parts = euler.positive_parts(u)
    assert parts.shape == (16, 2)
    assert_array_roundoff(parts, jnp.ones((16, 2)), n_ops=10, dtype="float64", label="rho, p")
    burgers = _model(M.BurgersRusanovPC)
    s = jnp.full((16, 1), -2.0)
    assert burgers.positive_parts(s).shape == (16, 0)
    assert_roundoff(float(burgers.total_entropy(s)) - 2.0, scale=2.0, n_ops=32, dtype="float64", label="S")
    assert_roundoff(float(burgers.entropy_scale(s)) - 2.0, scale=2.0, n_ops=32, dtype="float64", label="A")
    # Euler eta = -rho s/(gamma - 1), s = log p - gamma log rho: rho = 1, v = 0, p = e gives eta = -1/(gamma - 1).
    ue = jnp.tile(jnp.array([[1.0, 0.0, float(np.e) / (GAMMA - 1.0)]]), (16, 1))
    eta = -1.0 / (GAMMA - 1.0)
    assert_roundoff(float(euler.total_entropy(ue)) - eta, scale=-eta, n_ops=64, dtype="float64", label="S euler")
    assert_roundoff(float(euler.entropy_scale(ue)) + eta, scale=-eta, n_ops=64, dtype="float64", label="A euler")


def test_jit_eager_and_float32():
    """Jit equals eager (n_ops OPS_PER_FACE); float32 state gives a float32 rhs and step (dtype-generic)."""
    model = _model(M.EulerHLLCWENO5Z)
    for dtype in ("float64", "float32"):
        u = _euler_state(16, 3, dtype)
        eager = model.explicit_rhs(u, 0.0, {})
        jitted = eqx.filter_jit(model.explicit_rhs)(u, 0.0, {})
        assert eager.dtype == jitted.dtype == jnp.dtype(dtype)
        assert model.max_stable_dt(u, {}).dtype == jnp.dtype(dtype)
        assert_array_roundoff(jitted, eager, n_ops=OPS_PER_FACE, dtype=dtype, label=f"jit {dtype}")


def test_vmap_over_batch():
    """Batch contract: vmap of explicit_rhs over three states equals the per-state rhs (n_ops OPS_PER_FACE)."""
    model = _model(M.EulerRoeHartenMUSCLVanLeer)
    batch = jnp.stack([_euler_state(16, k) for k in range(3)])
    out = jax.vmap(lambda u: model.explicit_rhs(u, 0.0, {}))(batch)
    assert out.shape == (3, 16, 3)
    for b in range(3):
        assert_array_roundoff(
            out[b], model.explicit_rhs(batch[b], 0.0, {}), n_ops=OPS_PER_FACE, dtype="float64", label="vmap"
        )


@pytest.mark.parametrize(
    "cls", [M.AdvectionRusanovPC, M.BurgersHLLWENO5JS, M.EulerHLLCWENO5Z], ids=lambda c: c.__name__
)
def test_check_grads_explicit_rhs(cls):
    """Finite-difference check of jvp and vjp of explicit_rhs at random states (rows declaring vjp; float64)."""
    model = _model(cls, n=8)
    if cls.components.law is Euler1D:
        s = _euler_state(8, 8)
    else:
        s = jnp.asarray(np.random.default_rng(8).uniform(0.2, 1.0, (8, 1)))
    check_grads(lambda u: model.explicit_rhs(jnp.asarray(u), 0.0, {}), (s,), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted calls with the same shapes trace once (eqx.debug.assert_max_traces)."""
    model = _model(M.BurgersRoeHartenMUSCLSuperbee)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return model.explicit_rhs(u, 0.0, {})

    for k in range(3):
        f(jnp.full((16, 1), 0.5 + 0.1 * k))

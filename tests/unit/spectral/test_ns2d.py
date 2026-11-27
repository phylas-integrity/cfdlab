"""cfdlab.spectral.ns2d: VorticityNS2D, KolmogorovFlow2D, vorticity_advection, Energy2D, Enstrophy2D (section 9).

Hand values on two-shell trigonometric data, the ETD consistency, the Kolmogorov laminar state (nonlinear
term exactly zero, residual at round-off, a perturbation moves; contract section 8 P06-C05 companions),
shapes and dtypes, invalid configuration, gradients (registered models through ``require_ad_mode``) and
retracing.
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.registry.admodes import require_ad_mode
from cfdlab.spectral.cases import random_vorticity2d
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import FourierGrid, to_physical, to_spectral
from cfdlab.spectral.ns2d import Energy2D, Enstrophy2D, KolmogorovFlow2D, VorticityNS2D, vorticity_advection
from cfdlab.testing.invariants import CATALOG, run_case
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff
from cfdlab.time.exponential import check_linear_part

pytestmark = pytest.mark.unit

KEYS = {"vorticity": "spectral.ins2d.vorticity", "kolmogorov": "spectral.ins2d.kolmogorov"}


def _grid(n: int = 8) -> FourierGrid:
    return FourierGrid(shape=(n, n), lower=(0.0, 0.0), upper=(2 * math.pi, 2 * math.pi))


def _xy(g: FourierGrid) -> tuple[jnp.ndarray, jnp.ndarray]:
    c = g.coordinates("node")
    return c[..., 0], c[..., 1]


def _two_shell(g: FourierGrid) -> jnp.ndarray:
    x, y = _xy(g)
    return to_spectral(jnp.cos(x) + jnp.cos(2 * y), g)


def _models(g: FourierGrid) -> dict[str, VorticityNS2D | KolmogorovFlow2D]:
    return {
        "vorticity": VorticityNS2D(g, Dealiasing("two_thirds"), nu=0.1),
        "kolmogorov": KolmogorovFlow2D(g, Dealiasing("two_thirds"), nu=0.1, kf=2),
    }


def test_advection_hand_value():
    """Advection of omega = cos x + cos 2y: u = (-sin 2y / 2, sin x), so -u . grad omega = 1.5 sin x sin 2y."""
    g = _grid()
    x, y = _xy(g)
    got = to_physical(vorticity_advection(_two_shell(g), g, Dealiasing("two_thirds")), g)
    assert_array_roundoff(got, 1.5 * jnp.sin(x) * jnp.sin(2 * y), n_ops=4 * 3 * 2 + 4, dtype="float64", label="adv2d")


def test_streamfunction_velocity_observables_hand_values():
    """-Lap psi = omega: psi = cos x + cos(2y)/4; (u, v) = (psi_y, -psi_x); E = 0.5 (1/8 + 1/2), Z = 0.5 (Parseval)."""
    g = _grid()
    x, y = _xy(g)
    s = _two_shell(g)
    m = VorticityNS2D(g, Dealiasing("two_thirds"), nu=0.1)
    psi = to_physical(m.streamfunction(s), g)
    assert_array_roundoff(psi, jnp.cos(x) + 0.25 * jnp.cos(2 * y), n_ops=8, dtype="float64", label="psi")
    vel = m.velocity(s)
    assert vel.shape == (2, 8, 8)
    ref = jnp.stack([-0.5 * jnp.sin(2 * y), jnp.sin(x)])
    assert_array_roundoff(vel, ref, n_ops=8, dtype="float64", label="velocity")
    e = float(Energy2D(g)(s, 0.0, {}))
    z = float(Enstrophy2D(g)(s, 0.0, {}))
    assert_roundoff(abs(e - 0.3125), scale=0.3125, n_ops=2 * 64, dtype="float64", label="energy2d")
    assert_roundoff(abs(z - 0.5), scale=0.5, n_ops=2 * 64, dtype="float64", label="enstrophy2d")
    assert (Energy2D.name, Energy2D.units, Enstrophy2D.name, Enstrophy2D.units) == ("energy2d", "1", "enstrophy2d", "1")
    dt = float(m.max_stable_dt(s, {}))  # 1 / (0.5 * 2 + 1 * 2), K = 2
    assert_roundoff(abs(dt - 1.0 / 3.0), scale=1.0 / 3.0, n_ops=8, dtype="float64", label="dt2d")
    assert m.conserved_totals(s).shape == (0,)
    assert m.ops_per_step() == 10 * 3 + 20


def test_kolmogorov_forcing_and_laminar_hand_values():
    """Curl of f_x = chi sin(kf y) is -chi kf cos(kf y); laminar omega = -(chi / (nu kf)) cos(kf y) on [0, 2 pi)^2."""
    g = _grid(16)
    _, y = _xy(g)
    m = KolmogorovFlow2D(g, Dealiasing("two_thirds"), nu=0.25, chi=1.5, kf=3)
    f = to_physical(m.forcing(), g)
    assert_array_roundoff(f, -1.5 * 3 * jnp.cos(3 * y), n_ops=8, dtype="float64", label="forcing")
    w = to_physical(m.laminar_state(), g)
    assert_array_roundoff(w, -(1.5 / (0.25 * 3)) * jnp.cos(3 * y), n_ops=8, dtype="float64", label="laminar")
    assert m.forcing(jnp.float32).dtype == jnp.complex64
    assert m.forcing(jnp.complex128).dtype == jnp.complex128


@pytest.mark.parametrize("name", ["vorticity", "kolmogorov"])
def test_check_linear_part(name):
    """ETD consistency (Cox and Matthews 2002): implicit_rhs(s) equals L s of linear_part at round-off."""
    g = _grid(16)
    m = _models(g)[name]
    s = random_vorticity2d(g, seed=1, k0=5, amp=2.0)
    lin = m.linear_part()
    defect = float(check_linear_part(m, lin, s, 0.0, {}))
    scale = float(jnp.max(jnp.abs(lin.eigenvalues * s)))
    assert_roundoff(defect, scale=scale, n_ops=1, dtype="float64", label=f"{name}_linear_part")


def test_kolmogorov_nonlinear_term_is_zero():
    """At the laminar state only k_x = 0 modes are present, so omega_x = v = 0 and the advection is exactly 0.0."""
    m = registry.get(KEYS["kolmogorov"]).factory()
    s0 = m.laminar_state()
    adv = vorticity_advection(s0, m.grid, m.dealias)
    assert jnp.array_equal(adv, jnp.zeros_like(adv))


def test_kolmogorov_residual_roundoff():
    """Steady state: max|explicit_rhs + implicit_rhs| at the laminar state is round-off (scale nu kf^2 max|s0|)."""
    m = registry.get(KEYS["kolmogorov"]).factory()
    s0 = m.laminar_state()
    res = float(jnp.max(jnp.abs(m.explicit_rhs(s0, 0.0, {}) + m.implicit_rhs(s0, 0.0, {}))))
    scale = m.nu * m.kf**2 * float(jnp.max(jnp.abs(s0)))
    assert_roundoff(res, scale=scale, n_ops=m.ops_per_step(), dtype="float64", label="kolmogorov_residual")


def test_kolmogorov_perturbation_moves():
    """Non-vacuity of steady_state: a relative 1e-3 perturbation (R2, seed 4) moves and fails the check."""
    entry = registry.get(KEYS["kolmogorov"])
    case = entry.smoke_case()
    w0 = float(jnp.max(jnp.abs(to_physical(case.state0, case.model.grid))))
    pert = case.state0 + random_vorticity2d(case.model.grid, seed=4, k0=4, amp=1e-3 * w0)
    moved = float(jnp.max(jnp.abs(run_case(case, state0=pert) - pert)))
    print(f"kolmogorov perturbation moved by {moved:.3e} over {case.n_steps} steps")
    with pytest.raises(ToleranceError):
        CATALOG["steady_state"](entry, dataclasses.replace(case, state0=pert))


@pytest.mark.parametrize("name", ["vorticity", "kolmogorov"])
def test_shapes_dtypes_jit_vmap(name):
    """Shape and dtype contract: complex64 stays complex64; jit equals eager; vmap equals the per-state loop."""
    g = _grid(16)
    m = _models(g)[name]
    base = random_vorticity2d(g, seed=2, k0=5, amp=2.0)
    for real, cplx in ((jnp.float32, jnp.complex64), (jnp.float64, jnp.complex128)):
        s = base.astype(cplx)
        assert m.explicit_rhs(s, 0.0, {}).dtype == cplx
        assert m.implicit_rhs(s, 0.0, {}).dtype == cplx
        assert m.max_stable_dt(s, {}).dtype == real
        assert m.conserved_totals(s).dtype == real
        assert Energy2D(g)(s, 0.0, {}).dtype == real
        assert Enstrophy2D(g)(s, 0.0, {}).dtype == real
    eager = m.explicit_rhs(base, 0.0, {})
    jitted = eqx.filter_jit(m.explicit_rhs)(base, 0.0, {})
    assert_array_roundoff(jitted, eager, n_ops=m.ops_per_step(), dtype="float64", label=f"{name}_jit")
    batch = jnp.stack([base, random_vorticity2d(g, seed=3, k0=5, amp=2.0)])
    vm = jax.vmap(lambda v: m.explicit_rhs(v, 0.0, {}))(batch)
    assert vm.shape == (2, 16, 9)
    for i in range(2):
        assert_array_roundoff(
            vm[i], m.explicit_rhs(batch[i], 0.0, {}), n_ops=m.ops_per_step(), dtype="float64", label=f"{name}_vmap"
        )


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: VorticityNS2D(FourierGrid((8,), (0,), (1,)), Dealiasing("none"), nu=0.1), "ndim"),
        (lambda: VorticityNS2D(_grid(), Dealiasing("none"), nu=-1.0), "nu"),
        (lambda: KolmogorovFlow2D(FourierGrid((8,), (0,), (1,)), Dealiasing("none"), nu=0.1), "ndim"),
        (lambda: KolmogorovFlow2D(_grid(), Dealiasing("two_thirds"), nu=0.0, kf=1), "nu"),
        (lambda: KolmogorovFlow2D(_grid(), Dealiasing("two_thirds"), nu=0.1, kf=0), "kf"),
        (lambda: KolmogorovFlow2D(_grid(), Dealiasing("two_thirds"), nu=0.1, kf=3), "kf"),
    ],
    ids=["vorticity_ndim", "vorticity_nu_negative", "kolmogorov_ndim", "kolmogorov_nu_zero", "kf_lt_1", "kf_gt_kmax"],
)
def test_invalid_config_raises(call, match):
    """Section 2.2 ValueError rules: ndim != 2; nu < 0; Kolmogorov nu <= 0, kf < 1, kf > kmax (K = 2 at N = 8)."""
    with pytest.raises(ValueError, match=match):
        call()


@pytest.mark.parametrize("name", ["vorticity", "kolmogorov"])
def test_check_grads_registered_model(name):
    """explicit_rhs of the registered model is differentiable (check_grads order 1); modes via require_ad_mode."""
    entry = registry.get(KEYS[name])
    fwd = require_ad_mode(entry, "jvp").model
    rev = require_ad_mode(entry, "vjp_unrolled").model
    g = fwd.grid
    w = to_physical(random_vorticity2d(g, seed=8, k0=6, amp=1.0), g)

    def make(model):
        return jax.jit(lambda v: to_physical(model.explicit_rhs(to_spectral(v, g), 0.0, {}), g))

    check_grads(make(fwd), (w,), order=1, modes=["fwd"])
    check_grads(make(rev), (w,), order=1, modes=["rev"])


def test_check_grads_observables():
    """Energy and enstrophy are smooth quadratic forms of the physical vorticity (check_grads, fwd and rev)."""
    g = _grid(8)
    w = to_physical(random_vorticity2d(g, seed=9, k0=2, amp=1.0), g)
    for obs in (Energy2D(g), Enstrophy2D(g)):
        check_grads(jax.jit(lambda v, o=obs: o(to_spectral(v, g), 0.0, {})), (w,), order=1, modes=["fwd", "rev"])


@pytest.mark.parametrize("name", ["vorticity", "kolmogorov"])
def test_no_retrace(name):
    """Repeated jitted calls with equal shapes trace once (eqx.debug.assert_max_traces)."""
    g = _grid(16)
    m = _models(g)[name]

    @jax.jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s):
        return m.explicit_rhs(s, 0.0, {}) + m.implicit_rhs(s, 0.0, {})

    for seed in range(3):
        run(random_vorticity2d(g, seed=seed, k0=5, amp=1.0))

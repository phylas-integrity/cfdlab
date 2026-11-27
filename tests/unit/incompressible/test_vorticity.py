"""Unit tests of cfdlab.incompressible.vorticity (contract docs/design/phase-05.md sections 4.6 and 9).

Vorticity-streamfunction model with the Arakawa (1966) Jacobian, doi:10.1016/0021-9991(66)90015-5: the
exact hand value of the Jacobian, its discrete energy and enstrophy conservation and antisymmetry, the
streamfunction solve, consistency with the MAC model of Harlow and Welch (1965), doi:10.1063/1.1761178 (which
fixes the sign of the advection term), design order 2, the energy budget, the registry smoke case, and the
D4 checklist (dtype, jit, vmap, check_grads, retracing, invalid configuration).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.field import make_field
from cfdlab.fd.mac import mac_curl
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.incompressible.mac_model import make_mac
from cfdlab.incompressible.vorticity import (
    VORTICITY_ROW,
    VorticityStreamfunction,
    arakawa_jacobian,
    make_vorticity,
)
from cfdlab.linalg.fft_poisson import FFTPoissonSolver
from cfdlab.linalg.poisson import PoissonProblem
from cfdlab.testing.tolerances import assert_array_roundoff, assert_convergence_order, assert_roundoff
from cfdlab.time.explicit import RK4

pytestmark = pytest.mark.unit

TWO_PI = 2.0 * math.pi
F64 = jnp.float64


@eqx.filter_jit
def _rhs(m, w, params):
    return m.explicit_rhs(w, 0.0, params)


def _xy(m):
    c = m.grid.coordinates("node")
    return c[..., 0], c[..., 1]


def _random(m, seed, dtype=F64):
    return jax.random.normal(jax.random.key(seed), m.grid.shape, dtype)


def _smooth(m):
    """Vorticity ``sin x sin y + 0.5 cos(2x + y)`` and its continuum streamfunction (``-Lap psi = omega``)."""
    x, y = _xy(m)
    w = jnp.sin(x) * jnp.sin(y) + 0.5 * jnp.cos(2 * x + y)
    psi = 0.5 * jnp.sin(x) * jnp.sin(y) + 0.1 * jnp.cos(2 * x + y)
    return w, psi, x, y


def test_arakawa_hand_value():
    """J(sin x, sin y) = (sin h / h)^2 cos x cos y exactly for each of J++, J+x, Jx+ (Arakawa 1966)."""
    m = make_vorticity(shape=(16, 16))
    x, y = _xy(m)
    h = m.grid.spacing[0]
    j = arakawa_jacobian(jnp.sin(x), jnp.sin(y), h)
    expected = (math.sin(h) / h) ** 2 * jnp.cos(x) * jnp.cos(y)
    assert_roundoff(float(jnp.max(jnp.abs(j - expected))), scale=4.0 / h**2, n_ops=40, dtype=F64, label="J_hand")


def test_vorticity_arakawa_conserves():
    """Arakawa: sum psi J = sum omega J = sum J = 0 and J(a, b) = -J(b, a) for arbitrary periodic fields."""
    m = make_vorticity(shape=(16, 12), upper=(TWO_PI, 3.0))
    psi, w = _random(m, 1), _random(m, 2)
    h = math.sqrt(math.prod(m.grid.spacing))
    j = arakawa_jacobian(psi, w, h)
    for name, a in (("psi", psi), ("omega", w), ("one", jnp.ones_like(w))):
        val = float(jnp.sum(a * j))
        # each node of J sums 24 products |psi||omega| / (12 h^2): the summed term magnitudes of sum a J
        scale = float(jnp.sum(jnp.abs(a))) * 2 * float(jnp.max(jnp.abs(psi)) * jnp.max(jnp.abs(w))) / h**2
        assert_roundoff(abs(val), scale=scale, n_ops=16 * 12 + 40, dtype=F64, label=f"arakawa_{name}")
    anti = arakawa_jacobian(w, psi, h)
    assert_array_roundoff(anti, -j, n_ops=40, dtype=F64, label="arakawa_antisymmetric")


def test_streamfunction_hand_value():
    """-L psi = omega - mean: psi of 1 + sin x is h^2 sin x / (2 - 2 cos h) (discrete eigenvalue), zero mean."""
    m = make_vorticity(shape=(16, 8))
    x, _ = _xy(m)
    h = m.grid.spacing[0]
    psi = m.streamfunction(1.0 + jnp.sin(x))
    expected = h**2 / (2 - 2 * math.cos(h)) * jnp.sin(x)
    assert_array_roundoff(psi, expected, n_ops=4 * 7 + 8, dtype=F64, label="psi_hand")
    u, v = m.velocity(1.0 + jnp.sin(x))
    assert float(jnp.max(jnp.abs(u))) == 0.0
    v_ref = -(jnp.roll(expected, -1, axis=0) - expected) / h
    assert_array_roundoff(v, v_ref, n_ops=4 * 7 + 12, dtype=F64, label="velocity_hand")


@eqx.filter_jit
def _mac_vorticity_tendency(mac, vort, w, nu):
    """``mac_curl`` of the MAC tendency of the velocity of ``w`` (the vorticity equation of the MAC model)."""
    u = vort.velocity(w)
    r = mac.explicit_rhs(u, 0.0, {"nu": nu})
    fields = (
        make_field(r[0][..., None], mac.grid, "face0", ("u",)),
        make_field(r[1][..., None], mac.grid, "face1", ("v",)),
    )
    return mac_curl(fields).data[..., 0]


def test_sign_matches_mac_model():
    """Curl of the MAC tendency equals J(psi, omega) + nu L omega to O(h^2); the contract's -J differs by O(1)."""
    nu = 0.05
    hs, errs = [], []
    for n in (16, 32, 64):
        m = make_vorticity(shape=(n, n))
        w, _, _, _ = _smooth(m)
        ref = _mac_vorticity_tendency(make_mac(shape=(n, n)), m, w, nu)
        got = _rhs(m, w, {"nu": nu})
        errs.append(float(jnp.max(jnp.abs(got - ref))))
        hs.append(m.grid.spacing[0])
        if n == 64:
            viscous = nu * (-m.problem.apply(w))
            flipped = float(jnp.max(jnp.abs(2 * viscous - got - ref)))
    # reference_abs: the largest single term of the vorticity tendency, |u . grad omega| <= 2
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=2.0, label="sign_vs_mac", n_ops_hint=4 * 352)
    assert flipped > 0.1  # negative control: -J(psi, omega) + nu L omega is O(1) away from the MAC vorticity


def test_tendency_design_order_2():
    """Inviscid tendency J(psi_h, omega) converges to the continuum psi_x omega_y - psi_y omega_x at O(h^2)."""
    hs, errs = [], []
    for n in (16, 32, 64, 128):
        m = make_vorticity(shape=(n, n))
        w, _, x, y = _smooth(m)
        # continuum J(psi, omega) for psi = sin x sin y / 2 + cos(2x + y) / 10
        px = 0.5 * jnp.cos(x) * jnp.sin(y) - 0.2 * jnp.sin(2 * x + y)
        py = 0.5 * jnp.sin(x) * jnp.cos(y) - 0.1 * jnp.sin(2 * x + y)
        wx = jnp.cos(x) * jnp.sin(y) - jnp.sin(2 * x + y)
        wy = jnp.sin(x) * jnp.cos(y) - 0.5 * jnp.sin(2 * x + y)
        got = _rhs(m, w, {"nu": 0.0})
        errs.append(float(jnp.max(jnp.abs(got - (px * wy - py * wx)))))
        hs.append(m.grid.spacing[0])
    assert_convergence_order(hs, errs, expected=2.0, reference_abs=2.0, label="vorticity_tg_order", n_ops_hint=4 * 352)


def _filtered(m, seed):
    """Zero-mean smooth random vorticity (the smoke-state recipe with another key)."""
    nx, ny = m.grid.shape
    k2 = np.fft.fftfreq(nx, 1 / nx)[:, None] ** 2 + np.fft.fftfreq(ny, 1 / ny)[None, :] ** 2
    w = np.real(np.fft.ifft2(np.fft.fft2(np.asarray(_random(m, seed))) * np.exp(-k2 / 16)))
    return jnp.asarray(w - w.mean())


@pytest.mark.parametrize("nu", [0.0, 0.05])
def test_energy_identity(nu):
    """dE/dt = <psi, F> = -nu <omega, omega> exactly (Arakawa energy conservation, self-adjoint inverse)."""
    m = make_vorticity(shape=(32, 32))
    w = _filtered(m, 4)
    params = {"nu": nu}
    f = _rhs(m, w, params)
    rate = float(jax.jvp(m.kinetic_energy, (w,), (f,))[1])
    b = m.energy_budget(w, 0.0, params)
    term = float(b.terms["dissipation"])
    hxhy = math.prod(m.grid.spacing)
    assert_roundoff(
        abs(term + nu * hxhy * float(jnp.sum(w * w))),
        scale=hxhy * float(jnp.sum(w * w)),
        n_ops=2048,
        dtype=F64,
        label="diss",
    )
    assert_roundoff(
        abs(rate - term), scale=float(b.scale) + abs(term), n_ops=m.ops_per_step(), dtype=F64, label=f"energy_{nu}"
    )


def test_kinetic_energy_matches_mac():
    """E = h^2 sum psi omega / 2 equals <u, u>_W / 2 of the MAC velocity (summation by parts)."""
    m = make_vorticity(shape=(16, 12), upper=(TWO_PI, 3.0))
    mac = make_mac(shape=(16, 12), upper=(TWO_PI, 3.0))
    w = _random(m, 5)
    u = m.velocity(w)
    e_mac = float(mac.kinetic_energy(u))
    e = float(m.kinetic_energy(w))
    assert_roundoff(abs(e - e_mac), scale=e_mac, n_ops=2 * 16 * 12 + 40, dtype=F64, label="energy_vs_mac")
    div = float(jnp.max(jnp.abs(mac.projection.divergence(u))))
    umax = max(float(jnp.max(jnp.abs(a))) for a in u)
    assert_roundoff(div, scale=4 * umax / min(m.grid.spacing), n_ops=8, dtype=F64, label="velocity_div")


def test_circulation_and_totals():
    """Circulation sum omega h^2 is conserved by the tendency (sum J = sum L omega = 0); totals of 2 are 2 (2 pi)^2."""
    m = make_vorticity(shape=(16, 16))
    tot = m.conserved_totals(jnp.full(m.grid.shape, 2.0))
    assert tot.shape == (1,)
    assert_roundoff(abs(float(tot[0]) - 2 * TWO_PI**2), scale=2 * TWO_PI**2, n_ops=256, dtype=F64, label="totals")
    w = _random(m, 6)
    f = _rhs(m, w, {"nu": 0.1})
    # summed term magnitudes per node: Jacobian 2 |psi| |omega| / h^2 and Laplacian 8 nu |omega| / h^2
    psi_max, w_max, h = float(jnp.max(jnp.abs(m.streamfunction(w)))), float(jnp.max(jnp.abs(w))), m.grid.spacing[0]
    scale = TWO_PI**2 * (2 * psi_max * w_max + 0.8 * w_max) / h**2
    assert_roundoff(abs(float(m.conserved_totals(f)[0])), scale=scale, n_ops=m.ops_per_step(), dtype=F64, label="circ")
    assert float(jnp.max(jnp.abs(m.implicit_rhs(w, 0.0, {"nu": 0.1})))) == 0.0


def test_max_stable_dt_hand_value():
    """Stream function sin x: v = -(sin(x+h) - sin x)/h; bound min(h / max|v|, h^2 / (4 nu)) (CFL 1, diffusion 1)."""
    m = make_vorticity(shape=(16, 16))
    x, _ = _xy(m)
    h = m.grid.spacing[0]
    w = (2 - 2 * math.cos(h)) / h**2 * jnp.sin(x)
    vmax = float(jnp.max(jnp.abs(m.velocity(w)[1])))
    dt = float(m.max_stable_dt(w, {"nu": 0.001}))
    assert_roundoff(abs(dt - h / vmax), scale=h / vmax, n_ops=40, dtype=F64, label="dt_adv")
    dt = float(m.max_stable_dt(w, {"nu": 100.0}))
    assert_roundoff(abs(dt - h**2 / 400.0), scale=h**2, n_ops=8, dtype=F64, label="dt_diff")
    assert m.ops_per_step() == 4 * (40 + 4 * 8 + 8)


def _bad_config(rule):
    if rule == "arakawa_h":
        return lambda: arakawa_jacobian(jnp.zeros((4, 4)), jnp.zeros((4, 4)), 0.0)
    if rule == "omega_shape":
        m = make_vorticity(shape=(8, 8))
        return lambda: m.explicit_rhs(jnp.zeros((8, 7)), 0.0, {"nu": 0.1})
    per2 = (("periodic", "periodic"), ("periodic", "periodic"))
    if rule == "grid_ndim":
        g = StaggeredGrid(shape=(8,), lower=(0.0,), upper=(1.0,), periodic=(True,), halo=1)
        pb = PoissonProblem(grid=UniformGrid(shape=(8,), lower=(0.0,), upper=(1.0,), halo=1), kinds=per2[:1], sigma=0.0)
        return lambda: VorticityStreamfunction(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    twin = UniformGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), halo=1)
    pb = PoissonProblem(grid=twin, kinds=per2, sigma=0.0)
    if rule == "wall_axis":
        g = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1)
        return lambda: VorticityStreamfunction(grid=g, problem=pb, solver=FFTPoissonSolver(pb))
    g = StaggeredGrid(shape=(8, 8), lower=(0.0, 0.0), upper=(2.0, 1.0), periodic=(True, True), halo=1)
    return lambda: VorticityStreamfunction(grid=g, problem=pb, solver=FFTPoissonSolver(pb))


MATCH = {
    "grid_ndim": "2D only",
    "wall_axis": "periodic axes only",
    "problem_twin": "periodic Poisson twin",
    "omega_shape": "grid.shape",
    "arakawa_h": "h > 0",
}


@pytest.mark.parametrize("rule", list(MATCH))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules: 2D, periodic axes only, the periodic twin problem, array shapes, h > 0."""
    with pytest.raises(ValueError, match=MATCH[rule]):
        _bad_config(rule)()


def test_float32_preserved_and_jit_matches_eager():
    """Dtype contract: float32 vorticity gives float32 tendency and Jacobian; jit and eager agree to round-off."""
    m = make_vorticity(shape=(8, 8))
    w32 = _random(m, 5, jnp.float32)
    assert _rhs(m, w32, {"nu": 0.1}).dtype == jnp.float32
    assert arakawa_jacobian(w32, w32, 0.5).dtype == jnp.float32
    w = _random(m, 6)
    eager = m.explicit_rhs(w, 0.0, {"nu": 0.1})
    assert_array_roundoff(_rhs(m, w, {"nu": 0.1}), eager, n_ops=m.ops_per_step(), dtype=F64, label="jit_eager")


def test_vmap_matches_loop():
    """Batching over states with jax.vmap equals the per-state loop (shape contract under vmap)."""
    m = make_vorticity(shape=(8, 6))
    states = [_random(m, 10 + k) for k in range(3)]
    out = jax.vmap(lambda w: m.explicit_rhs(w, 0.0, {"nu": 0.1}))(jnp.stack(states))
    assert out.shape == (3, 8, 6)
    for k, w in enumerate(states):
        ref = _rhs(m, w, {"nu": 0.1})
        assert_array_roundoff(out[k], ref, n_ops=m.ops_per_step(), dtype=F64, label="vmap")


def test_check_grads():
    """explicit_rhs and arakawa_jacobian are polynomial after the linear solve: fwd and rev derivatives."""
    m = make_vorticity(shape=(6, 6))
    # check_grads perturbs with NumPy arrays; the jaxtyping hook requires jax.Array inputs
    rhs = jax.jit(lambda w, nu: m.explicit_rhs(jnp.asarray(w), 0.0, {"nu": nu}))
    check_grads(rhs, (_random(m, 8), 0.1), order=1, modes=["fwd", "rev"])
    jac = jax.jit(lambda a, b: arakawa_jacobian(jnp.asarray(a), jnp.asarray(b), 0.5))
    check_grads(jac, (_random(m, 9), _random(m, 10)), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted calls with the same shapes and dtypes trace once."""
    m = make_vorticity(shape=(8, 8))

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def rhs(w, nu):
        return m.explicit_rhs(w, 0.0, {"nu": nu})

    for k in range(3):
        rhs(_random(m, 20 + k), jnp.asarray(0.1 + 0.01 * k))


def test_registry_smoke_case():
    """Section 9 row: periodic 32 x 32, RK4, nu = 0.05, filtered random omega0 (key 3), max 1, dt 0.01, 8 steps."""
    case = VORTICITY_ROW.smoke_case()
    m = case.model
    assert isinstance(m, VorticityStreamfunction)
    assert isinstance(case.stepper, RK4)
    assert m.grid.shape == (32, 32)
    assert (case.dt, case.n_steps, case.params["nu"]) == (0.01, 8, 0.05)
    w0 = case.state0
    assert float(jnp.max(jnp.abs(w0))) == 1.0
    assert_roundoff(abs(float(jnp.mean(w0))), scale=1.0, n_ops=2048, dtype=F64, label="smoke_mean")
    # the recipe of section 9, recomputed independently in NumPy
    raw = np.asarray(jax.random.normal(jax.random.key(3), (32, 32), F64))
    k2 = np.fft.fftfreq(32, 1 / 32)[:, None] ** 2 + np.fft.fftfreq(32, 1 / 32)[None, :] ** 2
    ref = np.real(np.fft.ifft2(np.fft.fft2(raw) * np.exp(-k2 / 16)))
    ref = ref - ref.mean()
    assert_array_roundoff(w0, ref / np.max(np.abs(ref)), n_ops=4 * 32 * 32, dtype=F64, label="smoke_recipe")
    assert float(case.objective(w0)) > 0.0
    assert VORTICITY_ROW.metadata is VorticityStreamfunction.metadata
    assert VORTICITY_ROW.metadata.invariants == frozenset({"translation", "energy_budget"})
    assert VORTICITY_ROW.metadata.ad_modes == frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})

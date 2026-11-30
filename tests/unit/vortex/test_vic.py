"""cfdlab.vortex.vic: the M4' kernel, vortex-in-cell, remeshing and the remeshing stepper (contract section 3.9).

Sections: M4' values, support and moments 0 to 2 (Monaghan 1985), remeshing conserves sum Gamma, the linear impulse
and the second moments (moment conditions), the VIC velocity of a single Fourier mode against the discrete
closed form (P2M exact at cell centres, FFT Poisson eigenvalues, central differences), the uniform background,
``VICRemeshStepper`` bookkeeping, then the unit checklist.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import SnapshotRecorder
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.ibm.kernels import kernel_moments
from cfdlab.particles.container import ParticleContainer
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff
from cfdlab.time.integrate import integrate
from cfdlab.vortex.blobs import BlobState, GaussianBlobs, linear_impulse, second_moments, total_circulation
from cfdlab.vortex.stepping import FloatRK4
from cfdlab.vortex.vic import M4Prime, VICRemeshState, VICRemeshStepper, VortexInCell, remesh

pytestmark = pytest.mark.unit

N = 16
CELLS = N * N


def _grid(n=N, periodic=(True, True), lower=(0.0, 0.0), upper=(1.0, 1.0)):
    return StaggeredGrid(shape=(n, n), lower=lower, upper=upper, periodic=periodic, halo=1)


def _state(x, gamma, cap, dtype=jnp.float64):
    """First len(x) slots active, the rest inactive and zero."""
    x = np.asarray(x, float)
    m = x.shape[0]
    xs = np.zeros((cap, 2))
    xs[:m] = x
    g = np.zeros(cap)
    g[:m] = gamma
    p = ParticleContainer(
        positions=jnp.asarray(xs, dtype),
        velocities=jnp.zeros((cap, 2), dtype),
        volumes=jnp.asarray(np.where(np.arange(cap) < m, 1.0 / CELLS, 0.0), dtype),
        active=jnp.asarray(np.arange(cap) < m),
        overflow=jnp.zeros((), bool),
        ndim=2,
    )
    return BlobState(particles=p, gamma=jnp.asarray(g, dtype), sigma2=jnp.full(cap, 0.01, dtype))


def _random_state(m=30, cap=CELLS, seed=4, dtype=jnp.float64):
    rng = np.random.default_rng(seed)
    return _state(rng.uniform(0.3, 0.7, (m, 2)), 0.02 * (1.0 + 0.5 * rng.standard_normal(m)), cap, dtype)


def _centres(n=N):
    c = (np.arange(n) + 0.5) / n
    return np.stack(np.meshgrid(c, c, indexing="ij"), -1).reshape(-1, 2)


def _model(cap=CELLS, remesh_every=1):
    return VortexInCell(grid=_grid(), kernel=M4Prime(), remesh_every=remesh_every, cap=cap)


# --------------------------------------------------------------------------------------------
# M4' kernel
# --------------------------------------------------------------------------------------------


def test_m4prime_values_and_support():
    """M4' (Monaghan 1985): 1 - 5/2 r^2 + 3/2 |r|^3 on |r| < 1, (2 - |r|)^2 (1 - |r|) / 2 on 1 <= |r| < 2, 0 beyond."""
    r = jnp.asarray([0.0, 0.5, -0.5, 1.0, 1.5, -1.5, 2.0, 2.5, -3.0])
    expect = [1.0, 0.5625, 0.5625, 0.0, -0.0625, -0.0625, 0.0, 0.0, 0.0]
    assert_array_roundoff(M4Prime().phi(r), expect, n_ops=8, dtype="float64", label="m4prime_values")
    assert M4Prime.support == 4


def test_m4prime_moments_exact():
    """Moments 0 to 2 over integer shifts: sum phi = 1, sum (r - j) phi = 0, sum (r - j)^2 phi = 0 for every r."""
    r = jnp.linspace(-0.5, 0.5, 101)
    m = kernel_moments(M4Prime(), r)
    assert_array_roundoff(m["sum"], np.ones(101), n_ops=40, dtype="float64", label="m4_moment0")
    for name in ("first", "second"):
        assert_roundoff(float(jnp.max(jnp.abs(m[name]))), scale=4.0, n_ops=40, dtype="float64", label=f"m4_{name}")


def test_m4prime_check_grads():
    """M4' is C^1 (matching values and slopes at |r| = 0, 1, 2); check_grads away from the breakpoints."""
    check_grads(
        lambda r: M4Prime().phi(jnp.asarray(r)), (jnp.asarray([0.3, -0.7, 1.4, -1.8]),), order=1, modes=("fwd", "rev")
    )


# --------------------------------------------------------------------------------------------
# remeshing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cap", [CELLS, CELLS + 44], ids=["cap_cells", "cap_larger"])
def test_remesh_conserves_moments(cap):
    """M4' reproduces quadratics, so remeshing conserves sum Gamma, the impulse and J = sum Gamma x x^T."""
    s = _random_state(cap=cap)
    r = remesh(s, _grid(), M4Prime())
    x = np.asarray(r.particles.positions)
    act = np.asarray(r.particles.active)
    assert act[:CELLS].all()
    assert not act[CELLS:].any()
    assert_array_roundoff(x[:CELLS], _centres(), n_ops=4, dtype="float64", label="remesh_centres")
    assert not np.any(np.asarray(r.gamma)[CELLS:])
    assert_array_roundoff(
        np.asarray(r.particles.volumes)[:CELLS], np.full(CELLS, 1.0 / CELLS), n_ops=1, dtype="float64", label="v"
    )
    g = np.abs(np.asarray(s.gamma))
    xs = np.asarray(s.particles.positions)
    n_ops = 16 * cap
    s0 = float(g.sum())
    assert_roundoff(
        float(total_circulation(r) - total_circulation(s)), scale=s0, n_ops=n_ops, dtype="float64", label="c"
    )
    s1 = float(np.sum(g * np.max(np.abs(xs), 1)))
    d1 = float(jnp.max(jnp.abs(linear_impulse(r) - linear_impulse(s))))
    assert_roundoff(d1, scale=s1, n_ops=n_ops, dtype="float64", label="remesh_impulse")
    s2 = float(np.sum(g * np.sum(xs * xs, 1)))
    d2 = float(jnp.max(jnp.abs(second_moments(r) - second_moments(s))))
    assert_roundoff(d2, scale=s2, n_ops=n_ops, dtype="float64", label="remesh_second_moments")


def test_remesh_cap_below_cells_raises():
    """Remesh writes one particle per cell, so cap below the cell count raises ValueError naming both."""
    with pytest.raises(ValueError, match=r"cap.*100.*256"):
        remesh(_random_state(cap=100), _grid(), M4Prime())


# --------------------------------------------------------------------------------------------
# VIC velocity
# --------------------------------------------------------------------------------------------


def test_vic_velocity_fourier_mode():
    """VIC velocity of one Fourier mode equals the discrete closed form (P2M, FFT eigenvalue, central differences).

    Particles at cell centres with Gamma = h^2 sin(2 pi x): omega = sin(2 pi x) on the cells (M4prime interpolates),
    psi = omega / lambda with lambda = (4 / h^2) sin^2(pi h) (periodic FFT eigenvalue), u = (psi_y, -psi_x) by
    central differences, so u = (0, -cos(2 pi x) sin(2 pi h) / (h lambda)) at the particles (M2P exact at centres).
    """
    h = 1.0 / N
    xc = _centres()
    s = _state(xc, h * h * np.sin(2 * np.pi * xc[:, 0]), CELLS)
    model = _model()
    omega = np.asarray(model.vorticity(s))
    assert omega.shape == (N, N)
    assert_array_roundoff(omega.reshape(-1), np.sin(2 * np.pi * xc[:, 0]), n_ops=16, dtype="float64", label="p2m")
    lam = 4.0 / h**2 * math.sin(math.pi * h) ** 2
    uy = -np.cos(2 * np.pi * xc[:, 0]) * math.sin(2 * np.pi * h) / (h * lam)
    expect = np.stack([np.zeros(CELLS), uy], -1)
    u = model.velocity(s)
    n_ops = 40 * CELLS
    assert_array_roundoff(u, expect, n_ops=n_ops, dtype="float64", label="vic_fourier_velocity")
    tend = model.explicit_rhs(s, 0.0, {})
    assert_array_roundoff(tend.particles.positions, expect, n_ops=n_ops, dtype="float64", label="vic_tendency")
    assert jnp.array_equal(tend.gamma, jnp.zeros(CELLS))
    assert jnp.array_equal(tend.sigma2, jnp.zeros(CELLS))
    zero = model.implicit_rhs(s, 0.0, {})
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(zero) if leaf.dtype != jnp.bool_)


def test_vic_uniform_vorticity_is_background():
    """fft_poisson removes mean(omega): uniform vorticity (the background -sum Gamma / |Omega|) moves nothing."""
    s = _state(_centres(), np.full(CELLS, 0.3 / CELLS), CELLS)
    u = _model().velocity(s)
    assert_roundoff(float(jnp.max(jnp.abs(u))), scale=0.3, n_ops=40 * CELLS, dtype="float64", label="vic_background")


def test_vic_totals_dt_ops():
    """conserved_totals = (sum Gamma,); max_stable_dt = 0.5 h / max|u|; ops_per_step as documented."""
    s = _random_state()
    model = _model()
    g = np.asarray(s.gamma)
    assert_array_roundoff(model.conserved_totals(s), [g.sum()], n_ops=CELLS, dtype="float64", label="vic_totals")
    u = np.asarray(model.velocity(s))[np.asarray(s.particles.active)]
    expect = 0.5 / N / np.max(np.linalg.norm(u, axis=1))
    got = float(model.max_stable_dt(s, {}))
    assert_roundoff(got - expect, scale=expect, n_ops=40 * CELLS, dtype="float64", label="vic_dt")
    assert model.ops_per_step() == 4 * (3 * CELLS * 16 * 4 + 40 * CELLS) + CELLS * 16 * 4


# --------------------------------------------------------------------------------------------
# VICRemeshStepper
# --------------------------------------------------------------------------------------------


def _assert_same_state(a, b, n_ops):
    """Bool leaves equal; float leaves equal to round-off (lax.cond compiles its branch, eager does not)."""
    for p, q in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        assert p.dtype == q.dtype
        if p.dtype == jnp.bool_:
            assert jnp.array_equal(p, q)
        else:
            assert_array_roundoff(p, q, n_ops=n_ops, dtype="float64", label="remesh_stepper_state")


def test_remesh_stepper_bookkeeping():
    """remesh_every = 2: step 1 is the FloatRK4 step (count 1), step 2 remeshes after it (count reset to 0)."""
    s = _random_state()
    model = _model(remesh_every=2)
    st = VICRemeshStepper(inner=FloatRK4())
    ss = st.init(model, s, 0.0, 0.01, {})
    assert isinstance(ss, VICRemeshState)
    assert int(ss.count) == 0
    s1, ss1 = st.step(model, s, ss, 0.0, 0.01, {})
    a1, _ = FloatRK4().step(model, s, None, 0.0, 0.01, {})
    assert int(ss1.count) == 1
    _assert_same_state(s1, a1, model.ops_per_step())
    s2, ss2 = st.step(model, s1, ss1, 0.01, 0.01, {})
    a2, _ = FloatRK4().step(model, a1, None, 0.01, 0.01, {})
    r2 = remesh(a2, model.staggered, model.kernel)
    assert int(ss2.count) == 0
    _assert_same_state(s2, r2, model.ops_per_step())
    assert VICRemeshStepper.order == 4


def test_remesh_stepper_never_and_type_error():
    """remesh_every = 0 never remeshes (count grows); a model that is not a VortexInCell raises TypeError."""
    s = _random_state()
    model = _model(remesh_every=0)
    st = VICRemeshStepper(inner=FloatRK4())
    ss = st.init(model, s, 0.0, 0.01, {})
    for _ in range(3):
        s, ss = st.step(model, s, ss, 0.0, 0.01, {})
    assert int(ss.count) == 3
    assert int(jnp.sum(s.particles.active)) == 30
    with pytest.raises(TypeError, match="VortexInCell"):
        st.init(GaussianBlobs(sigma=0.1, cap=CELLS), s, 0.0, 0.01, {})
    with pytest.raises(TypeError, match="VortexInCell"):
        st.step(GaussianBlobs(sigma=0.1, cap=CELLS), s, ss, 0.0, 0.01, {})


def test_vic_circulation_through_integrate():
    """Sum Gamma is constant between remeshes (dGamma/dt = 0) and across remeshes (partition of unity)."""
    s0 = _random_state()
    model = _model(remesh_every=1)
    s, _ = integrate(
        model,
        VICRemeshStepper(inner=FloatRK4()),
        s0,
        t0=0.0,
        dt=0.01,
        n_snapshots=1,
        recorder=SnapshotRecorder((), 4),
        params={},
    )
    assert int(jnp.sum(s.particles.active)) == CELLS
    g = float(jnp.sum(jnp.abs(s0.gamma)))
    d = float(jnp.abs(total_circulation(s) - total_circulation(s0)))
    assert_roundoff(d, scale=g, n_ops=4 * model.ops_per_step(), dtype="float64", label="vic_circulation")


# --------------------------------------------------------------------------------------------
# unit checklist
# --------------------------------------------------------------------------------------------


def _staggered(ndim, periodic):
    return StaggeredGrid(shape=(4,) * ndim, lower=(0.0,) * ndim, upper=(1.0,) * ndim, periodic=periodic, halo=1)


_INVALID = {
    "grid_type": (
        lambda: VortexInCell(
            grid=UniformGrid((N, N), (0.0, 0.0), (1.0, 1.0), halo=1), kernel=M4Prime(), remesh_every=1, cap=CELLS
        ),
        "StaggeredGrid",
    ),
    "grid_ndim": (
        lambda: VortexInCell(grid=_staggered(3, (True,) * 3), kernel=M4Prime(), remesh_every=1, cap=64),
        "2D",
    ),
    "grid_periodic": (
        lambda: VortexInCell(grid=_grid(periodic=(True, False)), kernel=M4Prime(), remesh_every=1, cap=CELLS),
        "periodic",
    ),
    "remesh_every": (lambda: _model(remesh_every=-1), "remesh_every"),
    "cap": (lambda: _model(cap=CELLS - 1), "cap"),
}


@pytest.mark.parametrize("rule", list(_INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 ValueError rules of VortexInCell: grid not a 2D periodic StaggeredGrid, remesh_every < 0, cap."""
    make, field = _INVALID[rule]
    with pytest.raises(ValueError, match=field):
        make()


def test_int_config_accepted():
    """Integer grid bounds give the same model as float bounds (the grid coerces its static floats)."""
    a = VortexInCell(grid=_grid(lower=(0, 0), upper=(1, 1)), kernel=M4Prime(), remesh_every=1, cap=CELLS)
    assert a == _model()
    assert all(isinstance(v, float) for v in a.staggered.lower + a.staggered.upper)


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(jnp.float32, marks=pytest.mark.slow), jnp.float64],  # float32: measured 59.0 s loaded (amendment 1)
    ids=["float32", "float64"],
)
def test_shape_dtype_jit_vmap(dtype):
    """explicit_rhs and remesh keep shapes and dtype (float32 stays float32); jit, vmap and eager agree."""
    tag = str(np.dtype(dtype))
    s = _random_state(dtype=dtype)
    model = _model()
    out = model.explicit_rhs(s, 0.0, {})
    jit_out = eqx.filter_jit(model.explicit_rhs)(s, 0.0, {})
    gs = jnp.stack([s.gamma, 0.5 * s.gamma])
    vm = jax.vmap(lambda g_: model.explicit_rhs(eqx.tree_at(lambda t: t.gamma, s, g_), 0.0, {}))(gs)
    n_ops = 40 * CELLS
    for a, b, c in zip(jax.tree.leaves(out), jax.tree.leaves(jit_out), jax.tree.leaves(vm), strict=True):
        assert a.dtype == b.dtype == c.dtype
        assert c.shape == (2, *a.shape)
        if jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=n_ops, dtype=tag, label=f"vic_jit_{tag}")
            assert_array_roundoff(c[0], a, n_ops=n_ops, dtype=tag, label=f"vic_vmap_{tag}")
    r = remesh(s, model.staggered, model.kernel)
    rj = eqx.filter_jit(remesh)(s, model.staggered, model.kernel)
    for a, b in zip(jax.tree.leaves(r), jax.tree.leaves(rj), strict=True):
        assert a.shape == b.shape
        assert a.dtype == b.dtype
        if jnp.issubdtype(a.dtype, jnp.floating):
            assert a.dtype == dtype
            assert_array_roundoff(b, a, n_ops=16 * CELLS, dtype=tag, label=f"remesh_jit_{tag}")
    assert model.max_stable_dt(s, {}).dtype == dtype
    assert model.conserved_totals(s).dtype == dtype


def test_no_retrace():
    """Repeated jitted VIC tendencies with equal shapes trace once (eqx.debug.assert_max_traces)."""
    s = _random_state()
    model = _model()

    @eqx.debug.assert_max_traces(max_traces=1)
    def run(g):
        return model.explicit_rhs(eqx.tree_at(lambda t: t.gamma, s, g), 0.0, {}).particles.positions

    jr = jax.jit(run)
    jr(s.gamma)
    jr(2.0 * s.gamma)

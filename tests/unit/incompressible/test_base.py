"""Unit tests of cfdlab.incompressible.base (contract docs/design/phase-05.md section 4.1).

Abstract/final rule (KICKOFF Appendix D4) for AbstractForcing and AbstractProjectionModel, the hooks of the
MAC projection model (Harlow and Welch 1965, doi:10.1063/1.1761178; Chorin 1968,
doi:10.1090/S0025-5718-1968-0242392-2), and the D4 checklist of the final ConstantBodyForce.
"""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.core.interfaces import AbstractModel, SolverMetadata
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.incompressible.base import AbstractForcing, AbstractProjectionModel, ConstantBodyForce
from cfdlab.incompressible.projection import MACProjection, poisson_problem_for
from cfdlab.linalg.fft_poisson import FFTPoissonSolver

pytestmark = pytest.mark.unit

HOOKS = frozenset(
    {"velocity", "with_velocity", "explicit_part", "implicit_linear", "implicit_affine", "implicit_is_symmetric"}
)
MODEL_METHODS = frozenset({"explicit_rhs", "implicit_rhs", "max_stable_dt", "conserved_totals", "ops_per_step"})

_META = SolverMetadata(
    key="test.projection.model",
    family="fd",
    equations="ins2d",
    ad_modes=frozenset({"none"}),
    space_order=2,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


def _grid():
    return StaggeredGrid(shape=(8, 6), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, True), halo=1)


def _projection(g):
    pb = poisson_problem_for(g)
    return MACProjection(grid=g, problem=pb, solver=FFTPoissonSolver(pb))


def _zeros(u):
    return tuple(jnp.zeros_like(a) for a in u)


def _members(skip=frozenset()):
    """Return the method bodies of a test-local final projection model (state = MAC velocity)."""
    body = {
        "explicit_rhs": lambda self, s, t, params: s,
        "implicit_rhs": lambda self, s, t, params: _zeros(s),
        "max_stable_dt": lambda self, s, params: jnp.asarray(1.0),
        "conserved_totals": lambda self, s: jnp.zeros((0,)),
        "ops_per_step": lambda self: 1,
        "velocity": lambda self, s: s,
        "with_velocity": lambda self, s, u: u,
        "explicit_part": lambda self, s, t, params: _zeros(s),
        "implicit_linear": lambda self, s, params: s,
        "implicit_affine": lambda self, t, params: (jnp.zeros(()), jnp.zeros(())),
        "implicit_is_symmetric": lambda self: True,
    }
    return {k: v for k, v in body.items() if k not in skip}


def _model_class(skip=frozenset()):
    ns = {
        "__annotations__": {"grid": StaggeredGrid, "projection": MACProjection},
        "metadata": _META,
        **_members(skip),
    }
    ns["grid"] = eqx.field(static=True)
    return type("Probe", (AbstractProjectionModel,), ns)


@pytest.mark.parametrize("cls", [AbstractForcing, AbstractProjectionModel], ids=lambda c: c.__name__)
def test_abstract_not_instantiable(cls):
    """Abstract/final rule: an interface with abstract members cannot be instantiated."""
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_abstract_members():
    """Section 4.1: the declared abstract attributes and methods, and no concrete method on the abstract classes."""
    assert issubclass(AbstractProjectionModel, AbstractModel)
    assert frozenset({"grid", "projection"}) == AbstractProjectionModel.__abstractvars__
    assert frozenset({"metadata"}) == AbstractProjectionModel.__abstractclassvars__
    assert AbstractProjectionModel.__abstractmethods__ == HOOKS | MODEL_METHODS
    assert frozenset({"implicit"}) == AbstractForcing.__abstractvars__
    assert frozenset({"__call__", "linear_part", "affine_part"}) == AbstractForcing.__abstractmethods__
    for cls in (AbstractForcing, AbstractProjectionModel):
        own = [n for n, m in vars(cls).items() if inspect.isfunction(m) and not n.startswith("__")]
        assert own, cls
        assert all(getattr(vars(cls)[n], "__isabstractmethod__", False) for n in own), cls


def test_full_implementation_instantiates():
    """A class implementing every member is concrete; its hooks are callable on a MAC state."""
    g = _grid()
    m = _model_class()(grid=g, projection=_projection(g))
    u = (jnp.ones(g.measure("face0").shape), jnp.ones(g.measure("face1").shape))
    assert m.implicit_is_symmetric()
    assert m.velocity(m.with_velocity(u, u)) is u
    assert jax.tree.structure(m.explicit_part(u, 0.0, None)) == jax.tree.structure(u)


@pytest.mark.parametrize("missing", sorted(HOOKS))
def test_missing_hook_stays_abstract(missing):
    """Abstract/final rule: omitting any one fractional-step hook leaves the class abstract."""
    g = _grid()
    cls = _model_class(frozenset({missing}))
    with pytest.raises(TypeError, match="abstract"):
        cls(grid=g, projection=_projection(g))


def _u(dtype=jnp.float64):
    g = _grid()
    return (jnp.zeros(g.measure("face0").shape, dtype), jnp.zeros(g.measure("face1").shape, dtype))


def test_constant_force_hand_value():
    """Hand value: f = params["force"] on every face, no linear part, f(0, t) = force; explicit (implicit False)."""
    f = ConstantBodyForce()
    u = _u()
    p = {"force": (0.5, -2.0)}
    out = f(u, 0.0, p)
    for d, want in enumerate((0.5, -2.0)):
        assert out[d].shape == u[d].shape
        assert np.array_equal(np.asarray(out[d]), np.full(u[d].shape, want))
        assert np.array_equal(np.asarray(f.linear_part(u, p)[d]), np.zeros(u[d].shape))
        assert float(f.affine_part(0.0, p)[d]) == want
    assert f.implicit is False
    assert jax.tree.leaves(f) == []


def test_constant_force_affine_broadcasts():
    """Section 4.1 split f(u, t) = linear_part(u) + affine_part(t) holds after broadcasting the 0-d affine part."""
    f = ConstantBodyForce()
    u = _u()
    p = {"force": (1.25, 3.0)}
    for a, b, c in zip(f(u, 0.3, p), f.linear_part(u, p), f.affine_part(0.3, p), strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b + c))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_constant_force_dtype_and_jit(dtype):
    """D4 checklist: jit equals eager and the velocity dtype is preserved (float32 stays float32)."""
    f = ConstantBodyForce()
    u = _u(dtype)
    p = {"force": (0.5, -2.0)}
    eager = f(u, 0.0, p)
    jitted = eqx.filter_jit(f)(u, 0.0, p)
    for a, b in zip(eager, jitted, strict=True):
        assert a.dtype == dtype
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_constant_force_vmap():
    """D4 checklist: vmap over a batch of force parameters equals the per-sample values."""
    f = ConstantBodyForce()
    u = _u()
    fx = jnp.asarray([0.0, 1.0, 2.0])
    out = jax.vmap(lambda a: f(u, 0.0, {"force": (a, -a)}))(fx)
    assert out[0].shape == (3, *u[0].shape)
    for i, a in enumerate(np.asarray(fx)):
        assert np.array_equal(np.asarray(out[1][i]), np.full(u[1].shape, -a))


def test_constant_force_no_retrace():
    """D4 checklist: repeated calls with the same shapes compile once."""
    f = ConstantBodyForce()
    u = _u()

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(a):
        return f(u, 0.0, {"force": (a, a)})

    for a in (0.0, 1.0, 2.0):
        jax.block_until_ready(run(jnp.asarray(a)))


def test_constant_force_check_grads():
    """D4 checklist: the force is linear in params["force"]; fwd and rev derivatives match finite differences."""
    f = ConstantBodyForce()
    u = _u()
    check_grads(lambda a, b: f(u, 0.0, {"force": (a, b)}), (0.7, -0.3), order=2, modes=("fwd", "rev"))


@pytest.mark.parametrize("method", ["call", "affine"])
def test_invalid_config_raises(method):
    """D4 checklist: a force tuple whose length is not the number of velocity components raises ValueError."""
    f = ConstantBodyForce()
    p = {"force": (1.0, 2.0, 3.0)}
    call = (lambda: f(_u(), 0.0, p)) if method == "call" else (lambda: f.affine_part(0.0, p))
    with pytest.raises(ValueError, match="force"):
        call()

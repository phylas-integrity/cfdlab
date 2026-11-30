"""Unit tests of cfdlab.fsi.base (contract docs/design/phase-7F.md revision 2, section 3.1).

Abstract/final rule (KICKOFF Appendix D4) for the Dirichlet-Neumann partitions ``AbstractFluidPartition`` and
``AbstractStructurePartition`` (Causin, Gerbeau and Nobile 2005, doi:10.1016/j.cma.2004.12.005), and the D4
checklist (pytree structure, shape and dtype, jit, vmap, retracing, gradients) of the final records ``FSIState``
and ``CouplingSolution``.
"""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from jaxtyping import TypeCheckError

from cfdlab.fsi.base import AbstractFluidPartition, AbstractStructurePartition, CouplingSolution, FSIState

pytestmark = pytest.mark.unit

FLUID_METHODS = frozenset({"solve", "interface_work", "ops_per_solve"})
STRUCTURE_METHODS = frozenset({"solve", "interface_displacement", "predict", "energy", "ops_per_solve"})


def _fluid_members(skip=frozenset()):
    """Return a test-local fluid partition: the interface load is ``L = -k (x1 - x0)``, ``fs`` the last ``x``."""
    body = {
        "solve": lambda self, fs, x0, x1, dt, params: (x1, -params["k"] * (x1 - x0)),
        "interface_work": lambda self, fs, fs1, x0, x1, dt, params: jnp.vdot(-params["k"] * (x1 - x0), x1 - x0),
        "ops_per_solve": lambda self: 3,
    }
    return {k: v for k, v in body.items() if k not in skip}


def _structure_members(skip=frozenset()):
    """Return a test-local structure partition with state ``(x, v)`` and unit mass and stiffness."""
    body = {
        "solve": lambda self, ss, load, dt, params: (ss[0] + dt * ss[1], ss[1] + dt * load),
        "interface_displacement": lambda self, ss: ss[0],
        "predict": lambda self, ss, dt: ss[0] + dt * ss[1],
        "energy": lambda self, ss, params: 0.5 * jnp.vdot(ss[1], ss[1]) + 0.5 * jnp.vdot(ss[0], ss[0]),
        "ops_per_solve": lambda self: 4,
    }
    return {k: v for k, v in body.items() if k not in skip}


def _cls(base, members):
    return type("Probe" + base.__name__, (base,), members)


def _solution(dtype=jnp.float64, n_if=3):
    return CouplingSolution(
        x=jnp.arange(n_if, dtype=dtype),
        n_iter=jnp.asarray(7, dtype=jnp.int32),
        residual_norm=jnp.asarray(0.25, dtype=dtype),
        converged=jnp.asarray(True),
    )


@pytest.mark.parametrize("cls", [AbstractFluidPartition, AbstractStructurePartition], ids=lambda c: c.__name__)
def test_abstract_not_instantiable(cls):
    """Abstract/final rule: an interface with abstract members cannot be instantiated."""
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_abstract_members():
    """Section 3.1: the declared abstract methods, and no concrete method on the abstract partitions."""
    assert AbstractFluidPartition.__abstractmethods__ == FLUID_METHODS
    assert AbstractStructurePartition.__abstractmethods__ == STRUCTURE_METHODS
    for cls in (AbstractFluidPartition, AbstractStructurePartition):
        assert issubclass(cls, eqx.Module)
        own = [n for n, m in vars(cls).items() if inspect.isfunction(m) and not n.startswith("__")]
        assert own, cls
        assert all(getattr(vars(cls)[n], "__isabstractmethod__", False) for n in own), cls


def test_signatures():
    """Section 3.1: argument names and order of every abstract method (the Dirichlet-Neumann call contract)."""
    want = {
        (AbstractFluidPartition, "solve"): ["self", "fs", "x0", "x1", "dt", "params"],
        (AbstractFluidPartition, "interface_work"): ["self", "fs", "fs1", "x0", "x1", "dt", "params"],
        (AbstractFluidPartition, "ops_per_solve"): ["self"],
        (AbstractStructurePartition, "solve"): ["self", "ss", "load", "dt", "params"],
        (AbstractStructurePartition, "interface_displacement"): ["self", "ss"],
        (AbstractStructurePartition, "predict"): ["self", "ss", "dt"],
        (AbstractStructurePartition, "energy"): ["self", "ss", "params"],
        (AbstractStructurePartition, "ops_per_solve"): ["self"],
    }
    for (cls, name), args in want.items():
        assert list(inspect.signature(getattr(cls, name)).parameters) == args, (cls.__name__, name)
    assert inspect.signature(AbstractFluidPartition.ops_per_solve).return_annotation is int
    assert inspect.signature(AbstractStructurePartition.ops_per_solve).return_annotation is int


@pytest.mark.parametrize("missing", sorted(FLUID_METHODS))
def test_fluid_missing_method_stays_abstract(missing):
    """Abstract/final rule: omitting any one fluid-partition method leaves the class abstract."""
    with pytest.raises(TypeError, match="abstract"):
        _cls(AbstractFluidPartition, _fluid_members(frozenset({missing})))()


@pytest.mark.parametrize("missing", sorted(STRUCTURE_METHODS))
def test_structure_missing_method_stays_abstract(missing):
    """Abstract/final rule: omitting any one structure-partition method leaves the class abstract."""
    with pytest.raises(TypeError, match="abstract"):
        _cls(AbstractStructurePartition, _structure_members(frozenset({missing})))()


def test_partitions_hand_value():
    """A full implementation is concrete; one Dirichlet-Neumann pass reproduces the hand-computed values.

    With ``x^n = (1, 2)``, ``v^n = (1, -1)``, ``dt = 1/2`` and ``k = 2``: the predictor ``x^n + dt v^n`` is
    ``(3/2, 3/2)``, the load ``-k (x1 - x0)`` is ``(-1, 1)`` and the work ``<L, x1 - x0>`` is ``-1/2 - 1/2 = -1``.
    """
    fluid = _cls(AbstractFluidPartition, _fluid_members())()
    structure = _cls(AbstractStructurePartition, _structure_members())()
    ss = (jnp.asarray([1.0, 2.0]), jnp.asarray([1.0, -1.0]))
    params = {"k": jnp.asarray(2.0)}
    x0 = structure.interface_displacement(ss)
    x1 = structure.predict(ss, 0.5)
    fs1, load = fluid.solve(x0, x0, x1, 0.5, params)
    assert np.array_equal(np.asarray(x1), [1.5, 1.5])
    assert np.array_equal(np.asarray(load), [-1.0, 1.0])
    assert float(fluid.interface_work(x0, fs1, x0, x1, 0.5, params)) == -1.0
    assert float(structure.energy(ss, params)) == 3.5
    ss1 = structure.solve(ss, load, 0.5, params)
    assert np.array_equal(np.asarray(ss1[1]), [0.5, -0.5])
    assert (fluid.ops_per_solve(), structure.ops_per_solve()) == (3, 4)


def test_fsi_state_pytree():
    """D4 checklist: FSIState is a pytree whose leaves are the fluid then the structure leaves, any structure."""
    fluid = {"p": jnp.ones((4,)), "u": (jnp.zeros((2, 3)),)}
    structure = (jnp.asarray([1.0, 2.0]), jnp.asarray([3.0, 4.0]))
    s = FSIState(fluid=fluid, structure=structure)
    leaves, tdef = jax.tree.flatten(s)
    assert len(leaves) == 4
    assert leaves[0] is fluid["p"]
    assert leaves[-1] is structure[1]
    back = jax.tree.unflatten(tdef, leaves)
    assert isinstance(back, FSIState)
    assert jax.tree.structure(back.fluid) == jax.tree.structure(fluid)
    doubled = jax.tree.map(lambda a: 2 * a, s)
    assert np.array_equal(np.asarray(doubled.structure[1]), [6.0, 8.0])


def test_coupling_solution_fields():
    """Section 3.1: CouplingSolution stores x, n_iter, residual_norm, converged with their declared shapes."""
    sol = _solution()
    assert sol.x.shape == (3,)
    assert sol.n_iter.shape == sol.residual_norm.shape == sol.converged.shape == ()
    assert int(sol.n_iter) == 7
    assert float(sol.residual_norm) == 0.25
    assert bool(sol.converged)
    assert len(jax.tree.leaves(sol)) == 4


def test_coupling_solution_shape_contract():
    """D4 checklist: the jaxtyping hook rejects an interface vector that is not 1-D."""
    with pytest.raises(TypeCheckError, match="x"):
        CouplingSolution(
            x=jnp.zeros((2, 2)),
            n_iter=jnp.asarray(0, dtype=jnp.int32),
            residual_norm=jnp.asarray(0.0),
            converged=jnp.asarray(False),
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_records_dtype_and_jit(dtype):
    """D4 checklist: jit equals eager through both records and the dtype is preserved (float32 stays float32)."""
    sol = _solution(dtype)
    s = FSIState(fluid=sol.x, structure=(sol.x, 2 * sol.x))

    def f(s, sol):
        return FSIState(fluid=s.fluid + sol.x, structure=s.structure), eqx.tree_at(lambda c: c.x, sol, -sol.x)

    eager = f(s, sol)
    jitted = eqx.filter_jit(f)(s, sol)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted), strict=True):
        assert a.dtype == b.dtype
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert jitted[0].fluid.dtype == dtype
    assert jitted[1].x.dtype == jitted[1].residual_norm.dtype == dtype


def test_records_vmap():
    """D4 checklist: vmap over a batch of records adds a leading axis to every leaf."""
    xs = jnp.arange(6.0).reshape(2, 3)

    def make(x):
        sol = CouplingSolution(
            x=x, n_iter=jnp.asarray(1, dtype=jnp.int32), residual_norm=jnp.vdot(x, x), converged=jnp.asarray(True)
        )
        return FSIState(fluid=x, structure=sol)

    out = jax.vmap(make)(xs)
    assert out.fluid.shape == (2, 3)
    assert out.structure.x.shape == (2, 3)
    assert out.structure.residual_norm.shape == (2,)
    assert np.array_equal(np.asarray(out.structure.residual_norm), [5.0, 50.0])


def test_records_no_retrace():
    """D4 checklist: repeated calls with the same shapes compile once."""

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def run(s, sol):
        return s.structure + sol.residual_norm * sol.x

    for a in (0.0, 1.0, 2.0):
        sol = eqx.tree_at(lambda c: c.residual_norm, _solution(), jnp.asarray(a))
        jax.block_until_ready(run(FSIState(fluid=None, structure=jnp.ones(3)), sol))


def test_records_check_grads():
    """D4 checklist: a function of the record leaves is differentiable; fwd and rev match finite differences."""

    def f(x, y):
        x, y = jnp.asarray(x), jnp.asarray(y)  # check_grads passes NumPy arrays; the hook wants jax Arrays
        s = FSIState(fluid=x, structure={"y": y})
        sol = CouplingSolution(
            x=x * y, n_iter=jnp.asarray(0, dtype=jnp.int32), residual_norm=jnp.vdot(x, y), converged=jnp.asarray(True)
        )
        return jnp.vdot(s.fluid, s.structure["y"]) + jnp.sum(sol.x**2) + sol.residual_norm

    x = jnp.asarray([0.3, -1.2, 0.7])
    y = jnp.asarray([1.1, 0.4, -0.5])
    check_grads(f, (x, y), order=2, modes=("fwd", "rev"))
    g = jax.grad(lambda s: jnp.sum(s.fluid * s.structure))(FSIState(fluid=x, structure=y))
    assert isinstance(g, FSIState)
    assert np.array_equal(np.asarray(g.fluid), np.asarray(y))

"""Core interfaces import, abstract classes refuse instantiation (criterion P00-C09)."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from cfdlab.core import interfaces as I

pytestmark = pytest.mark.unit

ABSTRACT = [
    I.AbstractDomain,
    I.AbstractGrid,
    I.AbstractMesh,
    I.AbstractParticles,
    I.AbstractBoundaryCondition,
    I.AbstractOperator,
    I.AbstractModel,
    I.AbstractLinearSolver,
    I.AbstractNonlinearSolver,
    I.AbstractTimeStepper,
    I.AbstractObservable,
    I.AbstractEnergyBudget,
    I.AbstractGalilean,
]


@pytest.mark.parametrize("cls", ABSTRACT, ids=lambda c: c.__name__)
def test_abstract_not_instantiable(cls):
    """Abstract/final rule: an interface with abstract members cannot be instantiated."""
    with pytest.raises(TypeError, match="abstract"):
        cls()


def test_abstract_vars_are_not_fields():
    """AbstractVar declares an attribute without creating a dataclass field (Equinox semantics).

    Regression for the Phase 0 finding that `from __future__ import annotations` silently
    turned AbstractVar annotations into ordinary fields.
    """
    for cls in (I.AbstractDomain, I.AbstractGrid, I.AbstractMesh, I.AbstractParticles, I.AbstractOperator):
        assert [f.name for f in dataclasses.fields(cls)] == []
    assert frozenset({"ndim", "shape", "halo"}) == I.AbstractGrid.__abstractvars__
    assert frozenset({"metadata"}) == I.AbstractModel.__abstractclassvars__
    # IC-1: operator order and stencil width are instance attributes, not class variables.
    assert frozenset({"order", "stencil_width"}) == I.AbstractOperator.__abstractvars__
    assert not {"order", "stencil_width"} & set(I.AbstractOperator.__abstractclassvars__)


def test_operator_order_field():
    """IC-1: an operator implementing order and stencil_width as static fields instantiates.

    Covers both the `init=False` default form (fixed-order operator) and an init-argument form
    (order injected, as for an operator wrapping a stencil).
    """

    class Fixed(I.AbstractOperator):
        order: int | None = eqx.field(static=True, init=False, default=2)
        stencil_width: int | None = eqx.field(static=True, init=False, default=3)

        def __call__(self, u, t, params):
            return u

    class Injected(I.AbstractOperator):
        order: int | None = eqx.field(static=True)
        stencil_width: int | None = eqx.field(static=True)

        def __call__(self, u, t, params):
            return u

    fixed = Fixed()
    assert (fixed.order, fixed.stencil_width) == (2, 3)
    injected = Injected(order=4, stencil_width=None)
    assert (injected.order, injected.stencil_width) == (4, None)
    assert jax.tree_util.tree_leaves(injected) == []


def test_operator_missing_order_raises():
    """IC-1: an operator that implements __call__ but not order/stencil_width stays abstract."""

    class NoOrder(I.AbstractOperator):
        def __call__(self, u, t, params):
            return u

    with pytest.raises(TypeError, match="abstract attributes"):
        NoOrder()


def test_subclass_missing_abstract_var_raises():
    """A grid that implements the methods but not ndim/shape/halo is still abstract."""

    class Partial(I.AbstractGrid):
        def coordinates(self, location):
            return jnp.zeros((1, 1))

        def measure(self, location):
            return jnp.zeros((1,))

    with pytest.raises(TypeError, match="abstract attributes"):
        Partial()


def test_final_containers_construct():
    """Final containers are pytrees whose static fields stay out of the leaves."""
    sol = I.LinearSolution(
        value=jnp.ones(3), num_steps=jnp.asarray(2), residual_norm=jnp.asarray(0.0), converged=jnp.asarray(True)
    )
    assert eqx.filter(sol, eqx.is_array).value.shape == (3,)
    spec = I.ParameterSpec(names=("nu",), transforms=("log",), lower=jnp.zeros(1), upper=jnp.ones(1))
    assert len(jax.tree.leaves(spec)) == 2


def test_solver_metadata_frozen():
    """SolverMetadata is an immutable record with no GPL oracles by default."""
    m = I.SolverMetadata(
        key="k",
        family="f",
        equations="e",
        ad_modes=frozenset({"none"}),
        space_order=None,
        time_order=None,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.key = "other"  # type: ignore[misc]  # why: asserting immutability
    assert m.gpl_oracles == ()


def test_linearize_is_jacobian():
    """AbstractOperator.linearize returns the Jacobian: for u -> 3u it is 3 I."""

    class Points(I.AbstractDomain):
        ndim = 1

        def coordinates(self, location):
            return jnp.zeros((4, 1))

        def measure(self, location):
            return jnp.ones((4,))

    class Triple(I.AbstractOperator):
        order = None
        stencil_width = None

        def __call__(self, u, t, params):
            return I.Field(params * u.data, u.domain, u.location, u.names)

    u = I.Field(jnp.ones((4, 1)), Points(), "cell", ("q",))
    op = Triple().linearize(u, 0.0, jnp.asarray(3.0))
    assert isinstance(op, lx.AbstractLinearOperator)
    assert jnp.array_equal(op.as_matrix(), 3.0 * jnp.eye(4))


def test_energy_budget_constructs():
    """IC-1 (Phase 05): EnergyBudget is a final pytree whose leaves are the term values and the scale."""
    b = I.EnergyBudget(terms={"convection": jnp.asarray(0.0), "viscous": jnp.asarray(-2.0)}, scale=jnp.asarray(3.0))
    leaves = jax.tree.leaves(b)
    assert len(leaves) == 3
    assert float(sum(b.terms.values())) == -2.0
    assert float(b.scale) == 3.0


def test_energy_galilean_mixins_implementable():
    """IC-1 (Phase 05): a class implementing every mixin method instantiates; a partial one stays abstract."""

    class Both(I.AbstractEnergyBudget, I.AbstractGalilean):
        def kinetic_energy(self, s):
            return 0.5 * jnp.sum(s**2)

        def energy_budget(self, s, t, params):
            return I.EnergyBudget(terms={"none": jnp.zeros(())}, scale=jnp.zeros(()))

        def boost(self, s, velocity):
            return s + velocity[0]

        def galilean_lengths(self):
            return (1.0, None)

    class EnergyOnly(I.AbstractEnergyBudget):
        def kinetic_energy(self, s):
            return jnp.sum(s)

    m = Both()
    assert float(m.kinetic_energy(jnp.asarray([1.0, 1.0]))) == 1.0
    assert m.galilean_lengths() == (1.0, None)
    with pytest.raises(TypeError, match="abstract"):
        EnergyOnly()


def test_solver_entry_refine_field():
    """IC-2 (Phase 05): SolverEntry.refine is a trailing field defaulting to None; a callable round-trips."""
    assert [f.name for f in dataclasses.fields(I.SolverEntry)][-1] == "refine"
    m = I.SolverMetadata(
        key="k",
        family="f",
        equations="e",
        ad_modes=frozenset({"none"}),
        space_order=None,
        time_order=None,
        invariants=frozenset(),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )

    def factory():
        raise NotImplementedError

    def smoke():
        raise NotImplementedError

    def refine(k):
        raise NotImplementedError(k)

    plain = I.SolverEntry(m, factory, smoke)
    assert plain.refine is None
    family = I.SolverEntry(metadata=m, factory=factory, smoke_case=smoke, refine=refine)
    assert family.refine is refine
    assert dataclasses.replace(plain, refine=refine).refine is refine

"""Class hierarchy rules (KICKOFF Appendix D4; criterion P00-C09).

(a) a class with no abstract members has no subclasses (final);
(b) no subclass redefines a method that is concrete in a parent;
(c) every final model has metadata whose invariants exist in CATALOG and whose key is in
    the registry exactly once. Test fixtures in cfdlab.testing are exempt from (c): they
    are not solvers (docs/decisions/interfaces.md).
"""

import importlib
import inspect
import pkgutil

import pytest

import cfdlab
from cfdlab import registry
from cfdlab.core import interfaces as I
from cfdlab.testing.invariants import CATALOG

pytestmark = pytest.mark.unit

ROOTS = (
    I.AbstractDomain,
    I.AbstractBoundaryCondition,
    I.AbstractOperator,
    I.AbstractModel,
    I.AbstractLinearSolver,
    I.AbstractNonlinearSolver,
    I.AbstractTimeStepper,
    I.AbstractObservable,
    I.Field,
    I.LinearSolution,
    I.ParameterSpec,
    I.SnapshotRecorder,
)


def _cfdlab_classes() -> list[type]:
    for mod in pkgutil.walk_packages(cfdlab.__path__, "cfdlab."):
        importlib.import_module(mod.name)
    seen: dict[type, None] = {}
    stack = list(ROOTS)
    while stack:
        c = stack.pop()
        if c.__module__.startswith("cfdlab") and c not in seen:
            seen[c] = None
            stack.extend(c.__subclasses__())
    return list(seen)


def is_abstract(cls: type) -> bool:
    """Return True if the class has abstract methods, AbstractVars or AbstractClassVars."""
    return bool(
        getattr(cls, "__abstractmethods__", ())
        or getattr(cls, "__abstractvars__", ())
        or getattr(cls, "__abstractclassvars__", ())
    )


def final_violations(classes: list[type]) -> list[str]:
    """Return rule (a) violations: concrete classes with cfdlab subclasses."""
    out = []
    for c in classes:
        subs = [s for s in c.__subclasses__() if s.__module__.startswith("cfdlab")]
        if not is_abstract(c) and subs:
            out.append(f"{c.__qualname__} is concrete but subclassed by {[s.__qualname__ for s in subs]}")
    return out


def override_violations(classes: list[type]) -> list[str]:
    """Return rule (b) violations: methods redefining a concrete cfdlab parent method."""
    out = []
    for c in classes:
        for name, member in vars(c).items():
            if not inspect.isfunction(member) or (name.startswith("__") and name != "__call__"):
                continue
            for parent in c.__mro__[1:]:
                pm = vars(parent).get(name)
                if inspect.isfunction(pm) and parent.__module__.startswith("cfdlab"):
                    if not getattr(pm, "__isabstractmethod__", False):
                        out.append(f"{c.__qualname__}.{name} overrides concrete {parent.__qualname__}.{name}")
                    break
    return out


def test_concrete_classes_are_final():
    """Rule (a): concrete cfdlab classes have no subclasses."""
    classes = _cfdlab_classes()
    assert I.AbstractModel in classes
    assert final_violations(classes) == []


def test_no_concrete_method_overridden():
    """Rule (b): no cfdlab class redefines a concrete method of a parent."""
    assert override_violations(_cfdlab_classes()) == []


def test_final_models_registered():
    """Rule (c): every final cfdlab model is registered exactly once with known invariants."""
    keys = registry.keys()
    for c in _cfdlab_classes():
        if not issubclass(c, I.AbstractModel) or is_abstract(c) or c.__module__.startswith("cfdlab.testing"):
            continue
        assert keys.count(c.metadata.key) == 1, c.metadata.key
        assert c.metadata.invariants <= set(CATALOG), c.metadata.key


def test_fixture_models_declare_known_invariants():
    """Exempt fixtures still name only invariants that exist in CATALOG."""
    from cfdlab.testing import fixtures

    for c in (fixtures.LinearDecay, fixtures.Identity):
        assert c.metadata.invariants <= set(CATALOG)


def test_detectors_catch_violations():
    """The rule checkers flag a subclassed concrete class and overridden concrete methods."""

    class AbstractThing(I.AbstractObservable):
        def helper(self):
            return 1

    class Concrete(AbstractThing):
        name = "n"
        units = "u"

        def __call__(self, s, t, params):
            return s

    class Sub(Concrete):
        def helper(self):
            return 2

        def __call__(self, s, t, params):
            return 2 * s

    classes = [AbstractThing, Concrete, Sub]
    try:
        for c in classes:
            c.__module__ = "cfdlab._synthetic"
        subclassed = final_violations(classes)
        found = override_violations(classes)
    finally:
        for c in classes:
            c.__module__ = __name__
    assert any("Concrete is concrete but subclassed" in v for v in subclassed)
    assert any("Sub.helper overrides concrete" in v for v in found)
    assert any("Sub.__call__ overrides concrete" in v for v in found)

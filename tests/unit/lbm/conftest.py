"""Fixtures for the lbm unit tests (contract docs/design/phase-08.md section 9; step 6 is the only writer).

``lb_model`` returns the factory ``make(lattice, collision, shape, boundaries=(), *, row=None) -> model``: an
instance of a test-local final ``AbstractLatticeBoltzmannModel`` subclass whose ``row_lattice`` and
``row_collision`` are the given lattice name and collision class (or ``row = (name, cls)`` to build a mismatching
row for the row-class ValueError rule). The registered row classes land in step 8; before that the base class is
tested through these subclasses (the Phase 07 ``operator_model`` precedent). A helper module would not be importable
(``--import-mode=importlib``), so the classes live here. Their metadata key is not registered and their module is
not under ``cfdlab``, so tests/unit/core/test_class_hierarchy.py does not walk them.
"""

import functools
from typing import ClassVar

import equinox as eqx
import pytest

from cfdlab.core.interfaces import SolverMetadata
from cfdlab.lbm.boundaries import AbstractLatticeBoundary
from cfdlab.lbm.collision import AbstractCollision
from cfdlab.lbm.lattices import Lattice
from cfdlab.lbm.models import AbstractLatticeBoltzmannModel

_META = SolverMetadata(
    key="test.lb_model",
    family="lbm",
    equations="lbm",
    ad_modes=frozenset(),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


@functools.cache
def _row_class(lattice_name: str, collision_cls: type) -> type[AbstractLatticeBoltzmannModel]:
    """Return the test-local final model class for one (lattice name, collision class) row."""

    class _LBModel(AbstractLatticeBoltzmannModel):
        """Final test model: the abstract base with the row's lattice and collision fixed."""

        metadata: ClassVar[SolverMetadata] = _META
        row_lattice: ClassVar[str] = lattice_name
        row_collision: ClassVar[type] = collision_cls
        lattice: Lattice
        collision: AbstractCollision
        shape: tuple[int, ...] = eqx.field(static=True)
        boundaries: tuple[AbstractLatticeBoundary, ...] = ()

    _LBModel.__name__ = f"_LBModel_{lattice_name}_{collision_cls.__name__}"
    return _LBModel


@pytest.fixture
def lb_model():
    """Return the factory ``make(lattice, collision, shape, boundaries=(), *, row=None)``."""

    def make(lattice, collision, shape, boundaries=(), *, row=None):
        name, cls = row if row is not None else (lattice.name, type(collision))
        return _row_class(name, cls)(lattice, collision, shape, tuple(boundaries))

    return make

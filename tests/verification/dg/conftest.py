"""Fixtures for the P07-C07 DG verification tests (contract section 15, step 24 is the only writer).

``operator_model`` returns the factory ``make(operator) -> _OperatorModel``: a test-local final
``AbstractModel`` wrapping a ``DGOperator1D`` or ``DGAdvectionOperator2D`` so the Phase 02 steppers (``RK4``,
``SSPRK3``) can integrate it before the registered DG models of step 25 exist. ``explicit_rhs = operator.rhs``,
``implicit_rhs = 0``, ``conserved_totals = operator.totals``; the metadata key is not registered. A helper module
would not be importable (``--import-mode=importlib``), so the wrapper lives here.
"""

from typing import Any, ClassVar

import jax.numpy as jnp
import pytest

from cfdlab.core.interfaces import AbstractModel, SolverMetadata
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D

_META = SolverMetadata(
    key="test.dg_operator_model",
    family="dg",
    equations="local",
    ad_modes=frozenset(),
    space_order=None,
    time_order=None,
    invariants=frozenset(),
    dtypes_verified=frozenset({"float64"}),
    references=(),
)


class _OperatorModel(AbstractModel[Any]):
    """Final test model: the semi-discrete DG system ``du/dt = operator.rhs(u)`` (explicit only)."""

    metadata: ClassVar[SolverMetadata] = _META
    operator: DGOperator1D | DGAdvectionOperator2D

    def explicit_rhs(self, s, t, params):
        """Return ``operator.rhs(s)``."""
        return self.operator.rhs(s)

    def implicit_rhs(self, s, t, params):
        """Return zeros: there is no implicit part."""
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        """Return a nominal bound (unused: the tests set ``dt`` themselves)."""
        return jnp.asarray(1.0, s.dtype)

    def conserved_totals(self, s):
        """Return ``operator.totals(s)``."""
        return self.operator.totals(s)

    def ops_per_step(self) -> int:
        """Return ``3 K n_loc ncomp (4 n_loc + 20)`` (the step-25 model formula of contract section 3.16)."""
        cells = self.operator.mesh.cells
        ncomp = self.operator.law.ncomp if isinstance(self.operator, DGOperator1D) else 1
        n_loc = int(cells.shape[1])
        return 3 * int(cells.shape[0]) * n_loc * ncomp * (4 * n_loc + 20)


@pytest.fixture
def operator_model():
    """Return the factory ``make(operator) -> _OperatorModel``."""

    def make(operator):
        return _OperatorModel(operator)

    return make

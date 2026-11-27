"""Checkpointing, Taylor tests and adjoints (Phase 11).

Exports every public name of docs/design/phase-11.md sections 3.1 to 3.6 (contract section 5).
"""

from cfdlab.adjoint.checkpoint import (
    AbstractCheckpointPolicy,
    Recursive,
    TwoLevel,
    Unrolled,
    balanced_two_level,
    reverse_temp_bytes,
)
from cfdlab.adjoint.continuous_burgers import (
    burgers_shock_time,
    characteristic_adjoint,
    characteristic_adjoint_cell_averages,
)
from cfdlab.adjoint.jacobian_spectrum import jacobian_singular_values
from cfdlab.adjoint.realview import flatten_real
from cfdlab.adjoint.steady_ift import model_residual, pseudo_time_state, steady_state
from cfdlab.adjoint.taylor import (
    H0_LADDER,
    MIN_STEP_RATIO,
    DotProductRecord,
    TaylorRecord,
    case_rollout,
    dot_product_defect,
    select_h0,
    step_sequence,
    taylor_remainders,
)

__all__ = [
    "H0_LADDER",
    "MIN_STEP_RATIO",
    "AbstractCheckpointPolicy",
    "DotProductRecord",
    "Recursive",
    "TaylorRecord",
    "TwoLevel",
    "Unrolled",
    "balanced_two_level",
    "burgers_shock_time",
    "case_rollout",
    "characteristic_adjoint",
    "characteristic_adjoint_cell_averages",
    "dot_product_defect",
    "flatten_real",
    "jacobian_singular_values",
    "model_residual",
    "pseudo_time_state",
    "reverse_temp_bytes",
    "select_h0",
    "steady_state",
    "step_sequence",
    "taylor_remainders",
]

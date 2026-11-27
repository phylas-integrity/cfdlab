"""Ghost-cell and weak boundary conditions (Phase 1)."""

from cfdlab.bc.ghost import (
    BoundaryData,
    ConvectiveOutflow,
    Dirichlet,
    GhostBC,
    Inflow,
    Neumann,
    NoSlip,
    Periodic,
    SideRule,
)
from cfdlab.bc.weak import PenaltyDirichlet, boundary_node_indices

__all__ = [
    "BoundaryData",
    "ConvectiveOutflow",
    "Dirichlet",
    "GhostBC",
    "Inflow",
    "Neumann",
    "NoSlip",
    "PenaltyDirichlet",
    "Periodic",
    "SideRule",
    "boundary_node_indices",
]

"""Nodal discontinuous Galerkin (Phase 7).

The registry rows and smoke cases live in cfdlab.dg.cases and are imported from there
(cfdlab.registry.entries imports them, so they are not re-exported here).
"""

from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.models import (
    DG_MODELS,
    AbstractDGModel1D,
    DGAdvectionCentral1D,
    DGAdvectionUpwind1D,
    DGAdvectionUpwind2D,
    DGBurgersRusanovTVB1D,
    DGEulerHLLCTVB1D,
)
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.dg.reference2d import ReferenceTriangle, dubiner_vandermonde, warp_blend_nodes
from cfdlab.dg.stepping import AbstractLimitedModel, LimitedSSPRK3

__all__ = [
    "DG_MODELS",
    "AbstractDGModel1D",
    "AbstractLimitedModel",
    "CentralFlux",
    "DGAdvectionCentral1D",
    "DGAdvectionOperator2D",
    "DGAdvectionUpwind1D",
    "DGAdvectionUpwind2D",
    "DGBurgersRusanovTVB1D",
    "DGEulerHLLCTVB1D",
    "DGMesh1D",
    "DGOperator1D",
    "DGTriangleMesh",
    "LimitedSSPRK3",
    "ReferenceInterval",
    "ReferenceTriangle",
    "TVBLimiter",
    "dubiner_vandermonde",
    "warp_blend_nodes",
]

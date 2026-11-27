"""Continuous Galerkin finite elements and Stokes (Phase 7)."""

from cfdlab.fem.constraints import DirichletConstraint, free_slip_dofs, no_slip_dofs
from cfdlab.fem.dofmap import DofMap
from cfdlab.fem.elements import LagrangeElement
from cfdlab.fem.forms import AbstractForm, DiffusionForm, DivergenceForm, LoadForm, MassForm, ViscousForm
from cfdlab.fem.navier_stokes import StabilizedNavierStokes
from cfdlab.fem.nitsche import NitscheDirichlet
from cfdlab.fem.poisson import PoissonProblem
from cfdlab.fem.quadrature import QuadratureRule, gauss_jacobi, gauss_legendre, quadrilateral_rule, triangle_rule
from cfdlab.fem.space import ElementGeometry, FunctionSpace
from cfdlab.fem.stokes import PSPGStokes, StokesSolution, TaylorHoodStokes, discrete_inf_sup
from cfdlab.fem.supg import AdvectionDiffusionSUPG

__all__ = [
    "AbstractForm",
    "AdvectionDiffusionSUPG",
    "DiffusionForm",
    "DirichletConstraint",
    "DivergenceForm",
    "DofMap",
    "ElementGeometry",
    "FunctionSpace",
    "LagrangeElement",
    "LoadForm",
    "MassForm",
    "NitscheDirichlet",
    "PSPGStokes",
    "PoissonProblem",
    "QuadratureRule",
    "StabilizedNavierStokes",
    "StokesSolution",
    "TaylorHoodStokes",
    "ViscousForm",
    "discrete_inf_sup",
    "free_slip_dofs",
    "gauss_jacobi",
    "gauss_legendre",
    "no_slip_dofs",
    "quadrilateral_rule",
    "triangle_rule",
]

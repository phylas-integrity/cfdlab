"""Time integration: integrate (Phase 0) and steppers (Phase 2).

Butcher tableaus and order-condition helpers live in cfdlab.time.tableaus and are imported from there.
"""

from cfdlab.time.cfl import CFLController, advective_dt, controlled_dt, diffusive_dt
from cfdlab.time.explicit import RK2, RK4, ForwardEuler, LowStorageRK3
from cfdlab.time.exponential import (
    ETD1,
    ETDRK2,
    ETDRK3,
    ETDRK4,
    DiagonalLinearOperator,
    ETDCoefficients,
    check_linear_part,
    phi_functions,
)
from cfdlab.time.imex import IMEXARK3, IMEXARS222
from cfdlab.time.implicit import BDF2, SDIRK2, SDIRK3, BackwardEuler, BDF2State, CrankNicolson
from cfdlab.time.integrate import integrate
from cfdlab.time.ssp import SSPRK2, SSPRK3
from cfdlab.time.symplectic import VelocityVerlet, VerletState

__all__ = [
    "BDF2",
    "ETD1",
    "ETDRK2",
    "ETDRK3",
    "ETDRK4",
    "IMEXARK3",
    "IMEXARS222",
    "RK2",
    "RK4",
    "SDIRK2",
    "SDIRK3",
    "SSPRK2",
    "SSPRK3",
    "BDF2State",
    "BackwardEuler",
    "CFLController",
    "CrankNicolson",
    "DiagonalLinearOperator",
    "ETDCoefficients",
    "ForwardEuler",
    "LowStorageRK3",
    "VelocityVerlet",
    "VerletState",
    "advective_dt",
    "check_linear_part",
    "controlled_dt",
    "diffusive_dt",
    "integrate",
    "phi_functions",
]

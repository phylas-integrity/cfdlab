"""Krylov, multigrid, FFT Poisson and preconditioners (Phase 2)."""

from cfdlab.linalg.dense import DenseLU
from cfdlab.linalg.fft_poisson import FFTPoissonSolver, fft_poisson_solve
from cfdlab.linalg.krylov import CG, GMRES, BiCGStab
from cfdlab.linalg.multigrid import MultigridSolver
from cfdlab.linalg.poisson import PoissonProblem, SideKind
from cfdlab.linalg.precond import (
    JacobiPreconditioner,
    SymmetricGaussSeidelPreconditioner,
    red_black_gauss_seidel,
    weighted_jacobi,
)
from cfdlab.linalg.sparse import bcoo_operator, probe_bcoo, to_bcoo
from cfdlab.linalg.sparse_direct import SparseDirect, SparsePattern

__all__ = [
    "CG",
    "GMRES",
    "BiCGStab",
    "DenseLU",
    "FFTPoissonSolver",
    "JacobiPreconditioner",
    "MultigridSolver",
    "PoissonProblem",
    "SideKind",
    "SparseDirect",
    "SparsePattern",
    "SymmetricGaussSeidelPreconditioner",
    "bcoo_operator",
    "fft_poisson_solve",
    "probe_bcoo",
    "red_black_gauss_seidel",
    "to_bcoo",
    "weighted_jacobi",
]

"""Fourier and Chebyshev spectral methods (Phase 6).

Smoke cases and registry rows live in cfdlab.spectral.cases and are imported from there (cfdlab.registry.entries
imports that module, so it is not re-exported here).
"""

from cfdlab.spectral.ad import rollout_objective
from cfdlab.spectral.channel import FourierChebyshevGrid, PoiseuilleChannel
from cfdlab.spectral.chebyshev import (
    ChebyshevDerivative,
    ChebyshevDirichletProblem,
    chebyshev_coefficients,
    chebyshev_differentiation_matrix,
    chebyshev_values,
)
from cfdlab.spectral.dealias import Dealiasing
from cfdlab.spectral.fourier import (
    FourierDerivative,
    FourierGrid,
    fourier_derivative,
    half_spectrum_weights,
    helmholtz_solve,
    nyquist_free_mask,
    parseval_mean_square,
    to_physical,
    to_spectral,
    wavenumbers,
)
from cfdlab.spectral.models1d import Burgers1D, KuramotoSivashinsky1D, conservative_convection
from cfdlab.spectral.ns2d import Energy2D, Enstrophy2D, KolmogorovFlow2D, VorticityNS2D, vorticity_advection
from cfdlab.spectral.ns3d import (
    DissipationRate3D,
    Helicity3D,
    KineticEnergy3D,
    RotationalNS3D,
    curl_hat,
    leray_project,
    taylor_green_state,
)
from cfdlab.spectral.orr_sommerfeld import (
    critical_point,
    max_growth,
    orr_sommerfeld_eigenvalues,
    orr_sommerfeld_operator,
)
from cfdlab.spectral.shen import ShenDirichletBasis

__all__ = [
    "Burgers1D",
    "ChebyshevDerivative",
    "ChebyshevDirichletProblem",
    "Dealiasing",
    "DissipationRate3D",
    "Energy2D",
    "Enstrophy2D",
    "FourierChebyshevGrid",
    "FourierDerivative",
    "FourierGrid",
    "Helicity3D",
    "KineticEnergy3D",
    "KolmogorovFlow2D",
    "KuramotoSivashinsky1D",
    "PoiseuilleChannel",
    "RotationalNS3D",
    "ShenDirichletBasis",
    "VorticityNS2D",
    "chebyshev_coefficients",
    "chebyshev_differentiation_matrix",
    "chebyshev_values",
    "conservative_convection",
    "critical_point",
    "curl_hat",
    "fourier_derivative",
    "half_spectrum_weights",
    "helmholtz_solve",
    "leray_project",
    "max_growth",
    "nyquist_free_mask",
    "orr_sommerfeld_eigenvalues",
    "orr_sommerfeld_operator",
    "parseval_mean_square",
    "rollout_objective",
    "taylor_green_state",
    "to_physical",
    "to_spectral",
    "vorticity_advection",
    "wavenumbers",
]

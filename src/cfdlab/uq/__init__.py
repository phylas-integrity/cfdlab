"""Uncertainty quantification (Phase 11).

Exports every public name of docs/design/phase-11.md sections 3.7 to 3.13 (contract section 5). The Phase 2 NUTS
driver is not exported (a ``# PHASE2:`` block in cfdlab.uq.hmc_bridge).
"""

from cfdlab.uq.ensembles import ensemble_rollout, perturbed_states
from cfdlab.uq.hmc_bridge import (
    from_unconstrained,
    log_abs_det_jacobian,
    logdensity_fn,
    potential_fn,
    to_unconstrained,
)
from cfdlab.uq.laplace import GaussianPosterior, laplace_approximation, linear_gaussian_posterior
from cfdlab.uq.montecarlo import MCEstimate, mc_estimate
from cfdlab.uq.pce import PolynomialChaos, fit_pce, hermite_basis, total_degree_indices
from cfdlab.uq.sbc import sbc_ranks
from cfdlab.uq.sparse_grids import QuadratureRule, gauss_hermite, smolyak_gauss_hermite

__all__ = [
    "GaussianPosterior",
    "MCEstimate",
    "PolynomialChaos",
    "QuadratureRule",
    "ensemble_rollout",
    "fit_pce",
    "from_unconstrained",
    "gauss_hermite",
    "hermite_basis",
    "laplace_approximation",
    "linear_gaussian_posterior",
    "log_abs_det_jacobian",
    "logdensity_fn",
    "mc_estimate",
    "perturbed_states",
    "potential_fn",
    "sbc_ranks",
    "smolyak_gauss_hermite",
    "to_unconstrained",
    "total_degree_indices",
]

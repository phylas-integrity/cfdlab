"""delta-SPH: weakly compressible SPH with the Molteni-Colagrossi density diffusion term.

Discretization: the ``cfdlab.sph.wcsph`` right-hand side (continuity, pressure, artificial and Morris viscosity,
gravity, optional wall) with the density rate

``drho_i/dt = sum_j m_j v_ij . grad_i W_ij + delta h c0 sum_j V_j psi_ij . grad_i W_ij``,
``psi_ij = 2 (rho_j - rho_i) x_ji / (r_ij^2 + 0.01 h^2)``, ``V_j = m_j / rho_j``

(Molteni and Colagrossi 2009; ``cfdlab.sph.operators.delta_sph_rate``). The diffusion term damps the spurious
high-frequency density (pressure) noise of WCSPH.

Design order: no spatial order is claimed (``space_order = None``); ``PredictorKDK`` is order 2 in ``x``, ``v``.
``c_pair`` about 120 flops (``ops_pair``).

AD modes: with ``alpha = 0`` (the ``sph.deltawcsph.wendland2.kdk`` row) the right-hand side is pure ``jnp`` without
switches, ``C^2`` in the positions for the Wendland kernel away from the support boundary. Only forward mode (jvp)
is declared: the Phase 11 Taylor sweep gives p1 1.69 (Phase 09 amendment 16). Step 26 (amendment 21) traced this
to the particle-volume leaf: the rollout is smooth, but the sweep step of 1e-4 is a 2.5% change of volumes near
0.0039 and a large third-order term dominates, so the reverse modes stay withdrawn; ``alpha > 0`` adds the
artificial viscosity switch.

Invariants: the diffusion term is antisymmetric in the pair, so ``sum_i V_i D_i = 0`` and total mass is unchanged;
the momentum equation is that of WCSPH, so linear momentum is conserved to round-off on periodic boxes without walls
and angular momentum without the Morris term. Dtype-generic.

Limitations: the plain Molteni-Colagrossi form (no renormalised density gradient of Antuono et al. 2010); otherwise
as ``WCSPH``.

References
----------
- Molteni, D. and Colagrossi, A. (2009). A simple procedure to improve the pressure evaluation in hydrodynamic
  context using the SPH. Comput. Phys. Commun. 180, 861-872. doi:10.1016/j.cpc.2008.12.004
- Monaghan, J. J. (1992). Smoothed particle hydrodynamics. Annu. Rev. Astron. Astrophys. 30, 543-574.
  doi:10.1146/annurev.aa.30.090192.002551
- Morris, J. P., Fox, P. J. and Zhu, Y. (1997). Modeling low Reynolds number incompressible flows using SPH.
  J. Comput. Phys. 136, 214-226. doi:10.1006/jcph.1997.5776
"""

from typing import ClassVar

import equinox as eqx
from jaxtyping import Array, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import Params, SolverMetadata
from cfdlab.particles.cell_list import CellListSpec
from cfdlab.sph.eos import TaitEOS
from cfdlab.sph.kernels import AbstractSPHKernel
from cfdlab.sph.operators import PairGeometry, delta_sph_rate
from cfdlab.sph.walls import AbstractSPHWall, SPHState
from cfdlab.sph.wcsph import (
    AbstractSPHModel,
    check_wcsph_config,
    wcsph_max_stable_dt,
    wcsph_metadata,
    wcsph_rhs,
)

__all__ = ["DeltaWCSPH"]

_REFERENCES = (
    "10.1016/j.cpc.2008.12.004",
    "10.1146/annurev.aa.30.090192.002551",
    "10.1006/jcph.1997.5776",
)


class DeltaWCSPH(AbstractSPHModel):
    r"""Final. WCSPH plus delta-SPH density diffusion (Molteni and Colagrossi 2009).

    Parameters
    ----------
    kernel, eos, spec, h, cap, alpha, nu, eta, wall, ops_pair
        As ``cfdlab.sph.wcsph.WCSPH``.
    delta : float, default 0.1
        Density diffusion coefficient.

    Raises
    ------
    ValueError
        If ``h <= 0``, ``alpha < 0``, ``delta < 0``, ``nu < 0``, ``eta < 0`` (section 2.2), or the stricter checks of
        ``WCSPH``.

    Notes
    -----
    .. math:: \frac{d\rho_i}{dt} = \sum_j m_j \mathbf v_{ij} \cdot \nabla_i W_{ij}
        + \delta h c_0 \sum_j V_j \frac{2 (\rho_j - \rho_i) \mathbf x_{ji}}{r_{ij}^2 + 0.01 h^2} \cdot \nabla_i W_{ij}

    References
    ----------
    - Molteni and Colagrossi (2009), doi:10.1016/j.cpc.2008.12.004
    """

    # Reverse modes withdrawn pending step 26 (Phase 09 amendment 16).
    metadata: ClassVar[SolverMetadata] = wcsph_metadata("sph.deltawcsph.wendland2.kdk", frozenset({"jvp"}), _REFERENCES)

    kernel: AbstractSPHKernel
    eos: TaitEOS
    spec: CellListSpec
    h: float = eqx.field(static=True, converter=float)
    cap: int = eqx.field(static=True)
    alpha: float | int = eqx.field(static=True, converter=float, default=0.0)
    nu: float | int = eqx.field(static=True, converter=float, default=0.0)
    eta: float | int = eqx.field(static=True, converter=float, default=0.01)
    wall: AbstractSPHWall | None = None
    ops_pair: int = eqx.field(static=True, default=120)
    delta: float | int = eqx.field(static=True, converter=float, default=0.1)

    def __check_init__(self) -> None:
        """Validate the section 2.2 rules."""
        check_wcsph_config(self, alpha=self.alpha, nu=self.nu, eta=self.eta, ops_pair=self.ops_pair, cap=self.cap)
        if not self.delta >= 0:
            raise ValueError(f"delta must be >= 0, got {self.delta}")

    def _diffusion(self, pg: PairGeometry, m: Float[Array, " cap"], rho: Float[Array, " cap"]) -> Array:
        return delta_sph_rate(pg, m, rho, delta=self.delta, c0=self.eos.c0, h=self.h)

    def explicit_rhs(self, s: SPHState, t: ScalarLike, params: Params) -> SPHState:
        """Tendency ``(v, a, drho/dt)`` with the delta-SPH density rate (zero on wall and inactive slots).

        Parameters
        ----------
        s : SPHState
            State.
        t : ScalarLike
            Time (unused).
        params : PyTree
            Optional ``{"g": (ndim,)}``.

        Returns
        -------
        SPHState
            Tendency; ``nl_overflow`` is the overflow of the neighbour list built at ``s``.
        """
        return wcsph_rhs(
            self,
            s,
            params,
            alpha=self.alpha,
            nu=self.nu,
            eta=self.eta,
            wall=self.wall,
            density_diffusion=self._diffusion,
        )

    def max_stable_dt(self, s: SPHState, params: Params) -> Scalar:
        """Acoustic, viscous and body-force time-step limits, as ``WCSPH``.

        Parameters
        ----------
        s : SPHState
            State.
        params : PyTree
            Optional ``"g"``.

        Returns
        -------
        Scalar
            ``min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu, 0.25 sqrt(h / |g|))``, zero terms dropped.
        """
        return wcsph_max_stable_dt(self, s, params, self.nu)

    def ops_per_step(self) -> int:
        """Flop count per step, ``ops_pair cap max_neighbours``.

        Returns
        -------
        int
            ``c_pair x n_pairs``.
        """
        return self.ops_pair * self.cap * self.spec.max_neighbours

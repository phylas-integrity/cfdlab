"""Central numerical flux ``F(u_L, u_R) = (f(u_L) + f(u_R)) / 2`` for nodal DG face terms.

Discretization
    Pointwise average of the physical fluxes of the two face traces, broadcast over the leading axes
    (Hesthaven and Warburton 2008, section 2.2). For linear advection ``f = a u`` it is the ``theta = 0``
    member of ``F = a {u} - theta |a| [u] / 2``; Phase 03 ``Rusanov`` (``S = |a|``) is ``theta = 1``.
Design order
    Not applicable (pointwise); consistent, ``F(u, u) = f(u)``. With the central flux the DG order for linear
    advection is suboptimal for odd ``p`` (measured 3.156 at ``p = 3``, contract P07-C07), so no order is claimed.
AD modes
    Smooth wherever ``law.flux`` is: ``jvp``, reverse mode and ``vmap``.
Invariants
    Consistency, symmetry ``F(u_L, u_R) = F(u_R, u_L)``, conservation (one flux per face); with the central
    flux the semi-discrete DG energy of linear advection is conserved (zero jump dissipation).
Limitations
    No numerical dissipation: unstable for shocks and, fully discrete, it relies on the time integrator's
    stability region (SSPRK3 with a reduced step in the registry rows).

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications,
  Springer, 2008, doi:10.1007/978-0-387-72067-8.
"""

from jaxtyping import Array, Float

from cfdlab.fv.laws import AbstractConservationLaw
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux

__all__ = ["CentralFlux"]


class CentralFlux(AbstractNumericalFlux):
    """Final. Central (average) flux ``F = (f(u_L) + f(u_R)) / 2``.

    Notes
    -----
    No static configuration and therefore no ValueError rule.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import Burgers
    >>> float(CentralFlux()(Burgers(), jnp.array([2.0]), jnp.array([-1.0]))[0])
    1.25
    """

    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]:
        """Return the central flux.

        Parameters
        ----------
        law : AbstractConservationLaw
            Supplies ``flux``.
        u_l, u_r : Array of shape ``(*pts, ncomp)``
            Left and right face traces.

        Returns
        -------
        Array of shape ``(*pts, ncomp)``
            ``(f(u_l) + f(u_r)) / 2`` in the dtype of the traces.
        """
        return 0.5 * (law.flux(u_l) + law.flux(u_r))

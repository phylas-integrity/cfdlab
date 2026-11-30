"""Germano identity terms and the dynamic Smagorinsky coefficient (Germano et al. 1991, Lilly 1992).

Discretization
    Velocity half spectra ``s = rfftn(u)`` of shape ``(3, N_x, N_y, N_z / 2 + 1)`` on a 3D ``FourierGrid``.
    Filters are Fourier multipliers (``cfdlab.turbulence.les.filters``); products ``u_i u_j`` and
    ``|S| S_ij`` are formed pointwise in physical space on the same grid (no dealiasing: the identity
    is algebraic and holds for the discrete products). Gradients come from
    ``cfdlab.turbulence.les.base.velocity_gradient``. Volume averages ``<.>`` are plain means over the
    uniform nodes.
Design order
    None (spectral): every term is the exact filter of the grid products, up to rounding (about
    ``60 log2 N^3`` operations per entry for the Germano terms).
AD modes
    Pure ``jnp``: ``jvp``, reverse mode and ``vmap``. ``germano_terms`` is quadratic in ``s``
    (smooth everywhere). The coefficient is smooth where ``<L M> > 0``, ``<M M> > 0`` and
    ``|S| > 0``, ``|hat S| > 0`` at every node; the clip ``max(., 0)`` is part of the model (section
    6 of the Phase 10 contract) and no derivative is claimed on its tie, nor at ``|S| = 0`` (double
    ``jnp.where`` keeps it finite).
Invariants
    Germano identity ``L = T - hat(tau)`` for any pair of linear filters (round-off); Galilean
    invariance of ``L`` and ``M`` (a uniform velocity cancels); ``C_s^2`` is invariant under
    ``u -> lambda u``; ``C_s^2 >= 0``.
Limitations
    One global coefficient (volume average, homogeneous flows); no Lagrangian or local averaging.
    ``L`` is not made traceless; ``M`` is traceless for solenoidal ``u``, so only the deviatoric
    part of ``L`` enters ``<L M>`` in that case. The test-filter ratio is fixed at ``a = 2``.

References
----------
- M. Germano, U. Piomelli, P. Moin, W. H. Cabot, A dynamic subgrid-scale eddy viscosity model,
  Phys. Fluids A 3, 1760-1765, 1991, doi:10.1063/1.857955.
- D. K. Lilly, A proposed modification of the Germano subgrid-scale closure method, Phys. Fluids A
  4, 633-635, 1992, doi:10.1063/1.858280.
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
"""

import math

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float

from cfdlab.spectral.fourier import FourierGrid, to_physical, to_spectral
from cfdlab.turbulence.les.base import strain_rate, velocity_gradient
from cfdlab.turbulence.les.filters import AbstractFilter, GaussianFilter

__all__ = ["DynamicSmagorinsky", "GermanoTerms", "germano_terms", "lilly_coefficient"]

_RATIO = 2.0  # test-filter to grid-filter width ratio a


def _check_velocity(s: Array, grid: FourierGrid) -> None:
    if grid.ndim != 3:
        raise ValueError(f"grid.ndim must be 3, got grid.ndim={grid.ndim}")
    expected = (3, *grid.spectral_shape())
    if tuple(s.shape) != expected:
        raise ValueError(f"s must have shape {expected}, got {tuple(s.shape)}")


def _outer(a: Array) -> Array:
    """Pointwise outer product ``a_i a_j`` over the leading component axis."""
    return a[:, None] * a[None, :]


def _apply(f: AbstractFilter, x: Float[Array, "*shape"], grid: FourierGrid) -> Float[Array, "*shape"]:
    """Filter a physical array (leading axes broadcast)."""
    return to_physical(f(to_spectral(x, grid), grid), grid)


def _magnitude(st: Float[Array, "3 3 *pts"]) -> Float[Array, "*pts"]:
    """``|S| = sqrt(2 S:S)`` with a double ``jnp.where`` (value 0 and finite derivative at ``S = 0``)."""
    q = 2.0 * jnp.sum(st * st, axis=(0, 1))
    pos = q > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, q, jnp.ones_like(q))), jnp.zeros_like(q))


class GermanoTerms(eqx.Module):
    """The three tensors of the Germano identity ``L = T - hat(tau)``.

    Attributes
    ----------
    L : Array of shape ``(3, 3, *grid.shape)``
        Resolved stress ``hat(bar u_i bar u_j) - hat(bar u_i) hat(bar u_j)``.
    T : Array of shape ``(3, 3, *grid.shape)``
        Test-level stress ``hat(bar(u_i u_j)) - hat(bar u_i) hat(bar u_j)``.
    hat_tau : Array of shape ``(3, 3, *grid.shape)``
        Test-filtered grid-level stress ``hat(bar(u_i u_j) - bar u_i bar u_j)``.

    References
    ----------
    - M. Germano et al., Phys. Fluids A 3, 1760-1765, 1991, doi:10.1063/1.857955.
    """

    L: Float[Array, "3 3 *phys"]
    T: Float[Array, "3 3 *phys"]
    hat_tau: Float[Array, "3 3 *phys"]


# why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
def germano_terms(
    s: Complex[Array, "3 *spec"],  # noqa: F821
    grid: FourierGrid,
    grid_filter: AbstractFilter,
    test_filter: AbstractFilter,
) -> GermanoTerms:
    """Return the Germano identity terms ``L``, ``T`` and ``hat(tau)`` of a velocity spectrum.

    Parameters
    ----------
    s : Complex array of shape ``(3, *grid.spectral_shape())``
        Half spectrum of the (unfiltered) velocity ``u``.
    grid : FourierGrid
        The 3D periodic grid.
    grid_filter : AbstractFilter
        The grid filter ``bar``.
    test_filter : AbstractFilter
        The test filter ``hat``.

    Returns
    -------
    GermanoTerms
        ``L``, ``T``, ``hat_tau`` of shape ``(3, 3, *grid.shape)`` (complex64 maps to float32).

    Raises
    ------
    ValueError
        If ``grid.ndim != 3`` or ``s.shape != (3, *grid.spectral_shape())``.

    Notes
    -----
    With ``tau_ij = bar(u_i u_j) - bar u_i bar u_j`` and
    ``T_ij = hat(bar(u_i u_j)) - hat(bar u_i) hat(bar u_j)``, linearity of ``hat`` gives the identity
    ``L_ij = T_ij - hat(tau_ij) = hat(bar u_i bar u_j) - hat(bar u_i) hat(bar u_j)`` (Germano et al.
    1991, eq. 7). Products are formed in physical space on ``grid``.

    References
    ----------
    - M. Germano et al., Phys. Fluids A 3, 1760-1765, 1991, doi:10.1063/1.857955.
    """
    _check_velocity(s, grid)
    u = to_physical(s, grid)
    bar_s = grid_filter(s, grid)
    bar_u = to_physical(bar_s, grid)
    hat_bar_u = to_physical(test_filter(bar_s, grid), grid)
    bar_uu_s = grid_filter(to_spectral(_outer(u), grid), grid)
    bar_uu = to_physical(bar_uu_s, grid)
    hh = _outer(hat_bar_u)
    t = to_physical(test_filter(bar_uu_s, grid), grid) - hh
    hat_tau = _apply(test_filter, bar_uu - _outer(bar_u), grid)
    ell = _apply(test_filter, _outer(bar_u), grid) - hh
    return GermanoTerms(L=ell, T=t, hat_tau=hat_tau)


def lilly_coefficient(L: Float[Array, "3 3 *pts"], M: Float[Array, "3 3 *pts"]) -> Float[Array, ""]:
    """Return Lilly's clipped least-squares coefficient ``max(<L_ij M_ij> / <M_ij M_ij>, 0)``.

    Parameters
    ----------
    L : Array of shape ``(3, 3, *pts)``
        Resolved (Leonard-type) stress.
    M : Array of the shape of ``L``
        Model tensor, ``L ~ C M``.

    Returns
    -------
    Array of shape ``()``
        The coefficient in the dtype of ``L`` and ``M``; 0 where ``<L M> <= 0`` or ``<M M> = 0``.

    Notes
    -----
    Minimizing ``<(L_ij - C M_ij)^2>`` over a constant ``C`` gives ``C = <L_ij M_ij> / <M_ij M_ij>``
    (Lilly 1992, eq. 9 with volume averaging). Negative values are clipped to 0 (no backscatter), the
    clipping of the Phase 10 inventory; the tie is not differentiated. ``<M M> = 0`` returns 0 without
    dividing.

    References
    ----------
    - D. K. Lilly, Phys. Fluids A 4, 633-635, 1992, doi:10.1063/1.858280.
    """
    lm = jnp.mean(jnp.sum(L * M, axis=(0, 1)))
    mm = jnp.mean(jnp.sum(M * M, axis=(0, 1)))
    ok = (lm > 0) & (mm > 0)
    return jnp.where(ok, lm / jnp.where(ok, mm, jnp.ones_like(mm)), jnp.zeros_like(lm))


class DynamicSmagorinsky(eqx.Module):
    """Final helper. Dynamic Smagorinsky coefficient ``C_s^2`` of a resolved velocity field.

    Parameters
    ----------
    width : float
        Grid-filter width ``Delta`` (static, finite and ``> 0``; int accepted). The test filter is
        ``GaussianFilter(2 Delta)``.

    Raises
    ------
    ValueError
        If ``width`` is not finite or not ``> 0``.

    Notes
    -----
    For the resolved field ``u`` (already grid filtered), with ``hat`` the test filter of width
    ``a Delta``, ``a = 2``:
    ``L_ij = hat(u_i u_j) - hat u_i hat u_j`` and
    ``M_ij = 2 Delta^2 (hat(|S| S_ij) - a^2 |hat S| hat S_ij)``, ``|S| = sqrt(2 S:S)``. The Germano
    identity with ``tau_ij^d = -2 C_s^2 Delta^2 |S| S_ij`` at both levels gives ``L_ij^d = C_s^2 M_ij``,
    solved in the least-squares sense of Lilly (1992) with volume averages and clipped:
    ``C_s^2 = max(<L_ij M_ij> / <M_ij M_ij>, 0)`` (``lilly_coefficient``). The model needs the whole
    field, so it is not an ``AbstractEddyViscosity``; the LES model forms
    ``nu_t = C_s^2 Delta^2 |S|``.

    References
    ----------
    - M. Germano et al., Phys. Fluids A 3, 1760-1765, 1991, doi:10.1063/1.857955.
    - D. K. Lilly, Phys. Fluids A 4, 633-635, 1992, doi:10.1063/1.858280.
    """

    width: float = eqx.field(static=True, converter=float)

    def __check_init__(self) -> None:
        """Validate that ``width`` is finite and ``> 0``."""
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError(f"width (Delta) must be finite and > 0, got width={self.width}")

    @property
    def ratio(self) -> float:
        """Test-filter to grid-filter width ratio ``a = 2``."""
        return _RATIO

    @property
    def test_filter(self) -> GaussianFilter:
        """The test filter ``GaussianFilter(a Delta)``."""
        return GaussianFilter(_RATIO * self.width)

    # why: the jaxtyping shape string "3 *spec" parses as a Python product, so ruff reads it as a forward reference
    def coefficient(self, s: Complex[Array, "3 *spec"], grid: FourierGrid) -> Float[Array, ""]:  # noqa: F821
        """Return the clipped dynamic coefficient ``C_s^2`` of a resolved velocity spectrum.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Half spectrum of the resolved velocity.
        grid : FourierGrid
            The 3D periodic grid.

        Returns
        -------
        Array of shape ``()``
            ``C_s^2 >= 0`` (complex64 maps to float32).

        Raises
        ------
        ValueError
            If ``grid.ndim != 3`` or ``s.shape != (3, *grid.spectral_shape())``.

        Notes
        -----
        ``hat S`` is the strain of ``hat u`` (filters commute with Fourier derivatives). See the class
        Notes for ``L`` and ``M``.
        """
        _check_velocity(s, grid)
        hat = self.test_filter
        u = to_physical(s, grid)
        hat_s = hat(s, grid)
        hat_u = to_physical(hat_s, grid)
        ell = _apply(hat, _outer(u), grid) - _outer(hat_u)
        st = strain_rate(velocity_gradient(s, grid))
        st_hat = strain_rate(velocity_gradient(hat_s, grid))
        m_hat = _apply(hat, _magnitude(st)[None, None] * st, grid)
        m = (2.0 * self.width**2) * (m_hat - (_RATIO**2) * (_magnitude(st_hat)[None, None] * st_hat))
        return lilly_coefficient(ell, m)

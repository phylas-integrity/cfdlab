"""Viscous and heat fluxes of the compressible Navier-Stokes equations at the faces of a tensor-product grid.

Discretization
    Newtonian stress with Stokes' hypothesis ``tau_ij = mu (d_i v_j + d_j v_i) - (2/3) mu (div v) delta_ij``,
    Fourier heat flux ``q = -k grad T`` with ``k = mu cp/Pr`` and ``T = p/(rho R)``, viscous flux of axis ``d``
    ``F_v^d = (0, tau_d1, ..., tau_dD, sum_j tau_dj v_j - q_d)`` (constant ``mu``, constant Prandtl number). At the
    face ``k`` of axis ``d`` between padded cells ``a = g - 1 + k`` and ``b = g + k`` (transverse axes restricted
    to the interior): face values ``(q_a + q_b)/2`` of ``q = (v, T)``; normal derivative ``(q_b - q_a)/(x_b -
    x_a)``; tangential derivative along ``e != d`` the average over cells ``a`` and ``b`` of the central
    differences ``(q_{+e} - q_{-e})/(x_{+e} - x_{-e})``, which reads one ghost layer of axis ``e`` at faces next to a
    boundary of ``e``. Cell centres are node midpoints: with the interior widths ``dx_e``, centre distances are
    ``(dx_i + dx_{i+1})/2``; ghost cells continue the width of the boundary cell (the ghost-centre rule of
    ``cfdlab.compressible.bc``).

Design order
    Second order on uniform and smoothly stretched grids; the face gradients are exact for linear velocity and
    temperature fields on any widths.

AD modes
    ``jvp`` and ``vjp``: pure ``jax.numpy`` arithmetic in the padded primitive data and the widths.

Invariants
    A uniform state gives zero flux bitwise; the stress tensor is symmetric and trace free (Stokes' hypothesis);
    the flux is linear in ``mu`` (``k`` scales with ``mu``); ``mu = 0`` returns zeros.

Limitations
    Constant ``mu`` and ``Pr``; on a periodic axis with non-uniform widths the ghost widths continue the boundary
    cell instead of wrapping (exact on uniform periodic axes); needs ``halo >= 1``.

References
----------
- Schlichting, H. and Gersten, K. (2017). Boundary-Layer Theory, 9th ed., chapter 3.
  doi:10.1007/978-3-662-52919-5
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.compressible.eos import IdealGas

__all__ = ["ViscousFlux"]


def _slice(x: Float[Array, "..."], axis: int, start: int, stop: int) -> Float[Array, "..."]:
    return jax.lax.slice_in_dim(x, start, stop, axis=axis)


def _along(vec: Float[Array, " n"], axis: int, ndim: int) -> Float[Array, "..."]:
    """Reshape a 1D array to broadcast along spatial ``axis`` of a ``(*spatial, ncomp)`` array."""
    return vec.reshape((*(-1 if k == axis else 1 for k in range(ndim)), 1))


def _interior(x: Float[Array, "..."], axes: list[int], halo: int, sizes: list[int]) -> Float[Array, "..."]:
    for e in axes:
        x = _slice(x, e, halo, halo + sizes[e])
    return x


class ViscousFlux(eqx.Module):
    """Final. Navier-Stokes viscous and heat flux with constant viscosity and Prandtl number.

    Parameters
    ----------
    eos : IdealGas
        Equation of state (``cp`` and ``T = p/(rho R)``).
    mu : float
        Dynamic viscosity, ``>= 0``.
    prandtl : float
        Prandtl number, ``> 0``.

    Raises
    ------
    ValueError
        If ``mu < 0`` or ``prandtl <= 0``; from ``face_flux`` if the shapes, ``axis`` or ``halo`` are inconsistent.

    Notes
    -----
    ``tau = mu (grad v + grad v^T) - (2/3) mu (div v) I``, ``q = -k grad T``, ``k = mu cp/Pr``,
    ``F_v^d = (0, tau_d., tau_d. v - q_d)`` (Schlichting and Gersten 2017, chapter 3); discretization of the module
    docstring.

    References
    ----------
    - Schlichting and Gersten (2017), chapter 3. doi:10.1007/978-3-662-52919-5

    Examples
    --------
    >>> ViscousFlux(eos=IdealGas(1.4, 1.0), mu=0.1, prandtl=0.7).conductivity()
    0.5
    """

    eos: IdealGas
    mu: float = eqx.field(static=True)
    prandtl: float = eqx.field(static=True)

    def __init__(self, eos: IdealGas, mu: float | int, prandtl: float | int) -> None:
        self.eos = eos
        self.mu = float(mu)
        self.prandtl = float(prandtl)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if not self.mu >= 0.0:
            raise ValueError(f"ViscousFlux mu must be >= 0, got {self.mu}")
        if not self.prandtl > 0.0:
            raise ValueError(f"ViscousFlux prandtl must be > 0, got {self.prandtl}")

    def conductivity(self) -> float:
        """Return the thermal conductivity ``k = mu cp/Pr``."""
        return self.mu * self.eos.cp / self.prandtl

    def diffusivity(self, rho: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
        """Return ``nu_eff = max(4/3, gamma/Pr) mu/rho``, the diffusion rate of the time-step rule.

        Parameters
        ----------
        rho : array of shape ``(*pts,)``
            Density.

        Returns
        -------
        array of shape ``(*pts,)``
            Effective kinematic diffusivity.
        """
        return max(4.0 / 3.0, self.eos.gamma / self.prandtl) * self.mu / rho

    def face_flux(
        self, w: Float[Array, "*padded ncomp"], widths: tuple[Float[Array, " _"], ...], axis: int, halo: int
    ) -> Float[Array, "*faces ncomp"]:
        """Return the viscous flux at the faces of ``axis``, unpermuted layout ``(rho, m_1..m_D, E)``.

        Parameters
        ----------
        w : array of shape ``(n_0 + 2 halo, ..., n_{D-1} + 2 halo, D + 2)``
            Padded primitive state ``(rho, v_1..v_D, p)``.
        widths : tuple of D arrays of shape ``(n_e,)``
            Interior cell widths per axis (node differences).
        axis : int
            Face-normal axis ``d``.
        halo : int
            Ghost layers ``g >= 1`` of ``w`` on every axis.

        Returns
        -------
        array of shape ``(n_0, ..., n_d + 1, ..., n_{D-1}, D + 2)``
            ``F_v^d`` at the faces of axis ``d``; zero mass component.

        Raises
        ------
        ValueError
            If ``halo < 1``, ``axis`` is outside ``0..D-1``, ``len(widths) != D`` or the shapes disagree.
        """
        dim = w.shape[-1] - 2
        g = halo
        if g < 1:
            raise ValueError(f"face_flux needs halo >= 1, got {halo}")
        if w.ndim != dim + 1 or len(widths) != dim:
            raise ValueError(f"w of shape {w.shape} and {len(widths)} widths do not describe a {dim}D state")
        if not 0 <= axis < dim:
            raise ValueError(f"axis must satisfy 0 <= axis < {dim}, got {axis}")
        sizes = [w.shape[e] - 2 * g for e in range(dim)]
        if any(widths[e].shape != (sizes[e],) for e in range(dim)):
            raise ValueError(f"widths {[x.shape for x in widths]} do not match the interior sizes {sizes}")
        faces = (*(n + 1 if e == axis else n for e, n in enumerate(sizes)), dim + 2)
        if self.mu == 0.0:
            return jnp.zeros(faces, w.dtype)
        ext = [jnp.concatenate([jnp.full((g,), dx[0]), dx, jnp.full((g,), dx[-1])]).astype(w.dtype) for dx in widths]
        temp = self.eos.temperature(w[..., 0], w[..., -1])
        q = jnp.concatenate([w[..., 1:-1], temp[..., None]], axis=-1)  # (v_1..v_D, T)
        others = [e for e in range(dim) if e != axis]
        n = sizes[axis]
        # Cells a = g - 1 .. g + n - 1 and b = a + 1 along the face-normal axis, interior transverse.
        qd = _slice(q, axis, g - 1, g + n + 1)
        qn = _interior(qd, others, g, sizes)
        q_a, q_b = _slice(qn, axis, 0, n + 1), _slice(qn, axis, 1, n + 2)
        e_d = _slice(ext[axis], 0, g - 1, g + n + 1)
        dist = 0.5 * (e_d[:-1] + e_d[1:])
        grads: dict[int, Array] = {axis: (q_b - q_a) / _along(dist, axis, dim)}
        for e in others:
            lo, hi = _slice(qd, e, g - 1, g - 1 + sizes[e]), _slice(qd, e, g + 1, g + 1 + sizes[e])
            ee = ext[e]
            den = 0.5 * ee[g - 1 : g - 1 + sizes[e]] + ee[g : g + sizes[e]] + 0.5 * ee[g + 1 : g + 1 + sizes[e]]
            cd = _interior((hi - lo) / _along(den, e, dim), [k for k in others if k != e], g, sizes)
            grads[e] = 0.5 * (_slice(cd, axis, 0, n + 1) + _slice(cd, axis, 1, n + 2))
        qf = 0.5 * (q_a + q_b)
        vf = qf[..., :dim]
        mu = self.mu
        div = sum((grads[i][..., i] for i in range(1, dim)), grads[0][..., 0])
        tau = [mu * (grads[axis][..., j] + grads[j][..., axis]) for j in range(dim)]
        tau[axis] = tau[axis] - (2.0 / 3.0) * mu * div
        work = sum((tau[j] * vf[..., j] for j in range(1, dim)), tau[0] * vf[..., 0])
        energy = work + self.conductivity() * grads[axis][..., dim]
        zero = jnp.zeros_like(energy)
        return jnp.stack([zero, *tau, energy], axis=-1)

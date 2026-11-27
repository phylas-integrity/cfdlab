"""Nodal DG strong-form semi-discrete operators: 1D conservation laws and 2D constant-coefficient advection.

Discretization
    1D (Hesthaven and Warburton 2008, eq. 3.5), periodic ``DGMesh1D``, nodal state ``s`` of shape
    ``(K, p + 1, ncomp)`` on the GLL nodes:
    ``du_K/dt = -(2/h) Dr f(u_K) + (2/h) M^{-1} [e_p (f(u_p) - F_R) - e_0 (f(u_0) - F_L)]`` with the face flux
    ``F_{K+1/2} = flux(law, u_K(r = 1), u_{K+1}(r = -1))`` and ``F_L`` of element ``K`` the ``F_R`` of ``K - 1``.
    2D (eq. 6.4), periodic ``DGTriangleMesh``, ``u_t + beta . grad u = 0`` with constant ``beta``:
    ``du/dt = -beta . grad u + LIFT (Fscale (beta.n u^- - F_n))``,
    ``F_n = (beta.n)(u^- + u^+)/2 - theta |beta.n| (u^+ - u^-)/2``, ``grad u = (rx Dr + sx Ds, ry Dr + sy Ds) u``.
Design order
    ``O(h^{p+1})`` in L2 with an upwind flux for smooth solutions (contract P07-C07 measures 2.095 to 5.003 in 1D
    and 2.042 to 3.978 in 2D); the central flux is not claimed.
AD modes
    Pure ``jnp``: ``jvp``, reverse mode and ``vmap`` of every method with respect to the state (piecewise for
    the ``max`` / ``min`` / branch selections inside Rusanov and HLLC).
Invariants
    Free stream (a constant state is steady); elementwise conservation ``(h/2) w . du_K/dt = -(F_{K+1/2} -
    F_{K-1/2})`` (1D) and ``int_K du/dt = -sum_faces int F_n`` (2D), exact in exact arithmetic because
    ``w^T Dr = e_p^T - e_0^T`` and ``1^T M M^{-1} e = 1``; the semi-discrete energy identity for linear advection
    ``dE/dt = jump_dissipation = -(theta |a|/2) sum_faces [u]^2`` (1D) and
    ``-(theta/2) sum_faces int |beta.n| [u]^2`` (2D, the GLL face mass).
Limitations
    Periodic uniform meshes only; 2D is scalar linear advection with constant ``beta`` (``# PHASE2:`` 2D systems
    and curved elements); the nonlinear 1D flux is collocated (``f(u)`` at the nodes, aliasing not filtered).
    ``jump_dissipation`` applies to ``LinearAdvection`` only (TypeError otherwise).

References
----------
- J. S. Hesthaven, T. Warburton, Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications,
  Springer, 2008, doi:10.1007/978-0-387-72067-8.
- B. Cockburn, C.-W. Shu, The Runge-Kutta discontinuous Galerkin method for conservation laws V:
  multidimensional systems, J. Comput. Phys. 141 (1998) 199-224, doi:10.1006/jcph.1998.5892.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, Scalar

from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.reference1d import ReferenceInterval
from cfdlab.fv.laws import AbstractConservationLaw, LinearAdvection
from cfdlab.fv.riemann.fluxes import AbstractNumericalFlux

__all__ = ["DGAdvectionOperator2D", "DGOperator1D"]


def _floats(t: tuple[float | int, float | int]) -> tuple[float, float]:
    return (float(t[0]), float(t[1]))


def _energy_terms(mass: Float[Array, "K n n"], s: Float[Array, "K n c"]) -> Float[Array, "K n n c"]:
    """Summands ``(1/2) u_i (J M)_ij u_j`` of the discrete energy (per element and component)."""
    return 0.5 * s[:, :, None, :] * mass[:, :, :, None] * s[:, None, :, :]


class DGOperator1D(eqx.Module):
    """Final, plain. Strong-form nodal DG operator for a 1D conservation law on a periodic ``DGMesh1D``.

    Parameters
    ----------
    mesh : DGMesh1D
        Periodic mesh of ``K`` elements of order ``p``.
    law : AbstractConservationLaw
        Phase 03 law (``LinearAdvection``, ``Burgers``, ``Euler1D``).
    flux : AbstractNumericalFlux
        Phase 03 ``Rusanov``, ``HLLC`` or ``cfdlab.dg.fluxes.CentralFlux``.

    Notes
    -----
    No static float configuration and no ValueError rule (contract section 2.2). States are arrays of shape
    ``(K, p + 1, ncomp)``; every method keeps their dtype (reference matrices are cast).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import LinearAdvection
    >>> from cfdlab.fv.riemann.fluxes import Rusanov
    >>> op = DGOperator1D(DGMesh1D(2, 1, 0.0, 1.0), LinearAdvection(1.0), Rusanov())
    >>> op.rhs(jnp.asarray([[[0.0], [1.0]], [[0.0], [0.0]]]))[..., 0].tolist()
    [[-2.0, -2.0], [8.0, -4.0]]
    """

    mesh: DGMesh1D
    law: AbstractConservationLaw
    flux: AbstractNumericalFlux

    def face_fluxes(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, "K ncomp"]:
        """Return the numerical flux at the right face of every element (periodic).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Array of shape ``(K, ncomp)``
            ``F_{K+1/2} = flux(law, u_K(1), u_{K+1}(-1))``.
        """
        return self.flux(self.law, s[:, -1], jnp.roll(s[:, 0], -1, axis=0))

    def rhs(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, "K np1 ncomp"]:
        """Return ``du/dt`` of the strong form (Hesthaven and Warburton 2008, eq. 3.5).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Array of shape ``(K, p + 1, ncomp)``
            ``-(2/h) Dr f + (2/h) M^{-1} [e_p (f_p - F_R) - e_0 (f_0 - F_L)]``.
        """
        ref = self.mesh.reference
        dr, minv = ref.Dr.astype(s.dtype), ref.Minv.astype(s.dtype)
        scale = 2.0 / self.mesh.h()
        f = self.law.flux(s)
        f_r = self.face_fluxes(s)
        f_l = jnp.roll(f_r, 1, axis=0)
        vol = -jnp.einsum("ij,kjc->kic", dr, f)
        surf = (
            minv[None, :, -1, None] * (f[:, -1] - f_r)[:, None, :]
            - minv[None, :, 0, None] * (f[:, 0] - f_l)[:, None, :]
        )
        return scale * (vol + surf)

    def cell_means(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, "K ncomp"]:
        """Return the element means ``mean_weights . u_K``.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Array of shape ``(K, ncomp)``
            Exact means of the nodal polynomials.
        """
        return jnp.einsum("j,kjc->kc", self.mesh.reference.mean_weights.astype(s.dtype), s)

    def totals(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, " ncomp"]:
        """Return the conserved totals ``sum_K (h/2) w . u_K`` (``w`` the row sums of ``M``).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Array of shape ``(ncomp,)``
            Integrals of every component over the domain.
        """
        w = (0.5 * self.mesh.h()) * jnp.sum(self.mesh.reference.M.astype(s.dtype), axis=1)
        return jnp.einsum("j,kjc->c", w, s)

    def _mass(self, s: Float[Array, "K np1 ncomp"]) -> Float[Array, "K np1 np1"]:
        m = (0.5 * self.mesh.h()) * self.mesh.reference.M.astype(s.dtype)
        return jnp.broadcast_to(m, (s.shape[0], *m.shape))

    def energy(self, s: Float[Array, "K np1 ncomp"]) -> Scalar:
        """Return ``E = (1/2) sum_K (h/2) u_K^T M u_K`` (summed over components; scalar laws).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Scalar
            The discrete L2 energy.
        """
        return jnp.sum(_energy_terms(self._mass(s), s))

    def energy_scale(self, s: Float[Array, "K np1 ncomp"]) -> Scalar:
        """Return the sum of the magnitudes of the summands of ``energy`` (round-off scale).

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, ncomp)``
            Nodal state.

        Returns
        -------
        Scalar
            ``(1/2) sum_K sum_ij |u_i (h/2) M_ij u_j|``.
        """
        return jnp.sum(jnp.abs(_energy_terms(self._mass(s), s)))

    def jump_dissipation(self, s: Float[Array, "K np1 1"]) -> Scalar:
        """Return the semi-discrete energy rate ``sum_faces [u] (F - a {u})`` of linear advection.

        Parameters
        ----------
        s : Array of shape ``(K, p + 1, 1)``
            Nodal state.

        Returns
        -------
        Scalar
            ``-(theta |a|/2) sum_faces [u]^2``: ``theta = 1`` for Rusanov (``S = |a|``), 0 for the central flux.

        Raises
        ------
        TypeError
            If the law is not ``LinearAdvection``.

        Notes
        -----
        With exact GLL mass and differentiation, ``sum_K (h/2) u^T M du/dt = sum_faces [u] (F - a {u})`` for
        ``f = a u`` and ``[u] = u^+ - u^-``; for ``F = a {u} - theta |a| [u] / 2`` this is
        ``-(theta |a|/2) sum [u]^2``.
        """
        if not isinstance(self.law, LinearAdvection):
            raise TypeError(f"jump_dissipation needs LinearAdvection, got {type(self.law).__name__}")
        u_m, u_p = s[:, -1], jnp.roll(s[:, 0], -1, axis=0)
        central = 0.5 * (self.law.flux(u_m) + self.law.flux(u_p))
        return jnp.sum((u_p - u_m) * (self.face_fluxes(s) - central))


class DGAdvectionOperator2D(eqx.Module):
    """Final, plain. Nodal DG operator for ``u_t + beta . grad u = 0`` (constant ``beta``) on ``DGTriangleMesh``.

    Parameters
    ----------
    mesh : DGTriangleMesh
        Periodic triangle mesh of order ``p``.
    beta : tuple of float or int
        Constant advection velocity ``(beta_x, beta_y)`` (static, stored as floats).
    theta : float or int
        Flux parameter: 1 upwind, 0 central (static, stored as float).

    Notes
    -----
    No ValueError rule (contract section 2.2). States have shape ``(K, np, 1)``. ``F_n = (beta.n)(u^- + u^+)/2 -
    theta |beta.n| (u^+ - u^-)/2``; the lifted term is ``beta.n u^- - F_n = (u^- - u^+)(beta.n - theta
    |beta.n|)/2`` (Hesthaven and Warburton 2008, eq. 6.4).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> op = DGAdvectionOperator2D(DGTriangleMesh((2, 2), 1, (0.0, 0.0), (1.0, 1.0)), (1, 0.5), 1)
    >>> float(jnp.max(jnp.abs(op.rhs(jnp.ones((8, 3, 1))))))
    0.0
    """

    mesh: DGTriangleMesh
    beta: tuple[float | int, float | int] = eqx.field(static=True, converter=_floats)
    theta: float | int = eqx.field(static=True, converter=float)

    def _traces(
        self, s: Float[Array, "K np 1"]
    ) -> tuple[Float[Array, "K 3 nfp"], Float[Array, "K 3 nfp"], Float[Array, "K 3"]]:
        """Interior and exterior traces on every face node and ``beta . n`` per face."""
        u = s[..., 0]
        u_m = u[:, self.mesh.reference.face_nodes]
        u_p = u.reshape(-1)[self.mesh.neighbor_nodes]
        geo = self.mesh.geometric
        bn = self.beta[0] * geo["nx"].astype(s.dtype) + self.beta[1] * geo["ny"].astype(s.dtype)
        return u_m, u_p, bn

    def rhs(self, s: Float[Array, "K np 1"]) -> Float[Array, "K np 1"]:
        """Return ``du/dt = -beta . grad u + LIFT (Fscale (beta.n u^- - F_n))``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Array of shape ``(K, np, 1)``
            Semi-discrete right-hand side in the dtype of ``s``.
        """
        ref, geo = self.mesh.reference, self.mesh.geometric
        u = s[..., 0]
        ur = jnp.einsum("ij,kj->ki", ref.Dr.astype(s.dtype), u)
        us = jnp.einsum("ij,kj->ki", ref.Ds.astype(s.dtype), u)
        g = {k: geo[k].astype(s.dtype)[:, None] for k in ("rx", "sx", "ry", "sy")}
        ux, uy = g["rx"] * ur + g["sx"] * us, g["ry"] * ur + g["sy"] * us
        u_m, u_p, bn = self._traces(s)
        du = 0.5 * (u_m - u_p) * (bn - self.theta * jnp.abs(bn))[..., None]
        scaled = (geo["Fscale"].astype(s.dtype)[..., None] * du).reshape(u.shape[0], -1)
        out = -(self.beta[0] * ux + self.beta[1] * uy) + jnp.einsum("im,km->ki", ref.lift.astype(s.dtype), scaled)
        return out[..., None]

    def _mass(self, s: Float[Array, "K np 1"]) -> Float[Array, "K np np"]:
        jac = self.mesh.geometric["J"].astype(s.dtype)
        return jac[:, None, None] * self.mesh.reference.M.astype(s.dtype)[None]

    def cell_means(self, s: Float[Array, "K np 1"]) -> Float[Array, "K 1"]:
        """Return the element means ``1^T M u_K / 1^T M 1`` (reference area 2).

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Array of shape ``(K, 1)``
            Exact means of the nodal polynomials.
        """
        w = 0.5 * jnp.sum(self.mesh.reference.M.astype(s.dtype), axis=1)
        return jnp.einsum("j,kjc->kc", w, s)

    def totals(self, s: Float[Array, "K np 1"]) -> Float[Array, " 1"]:
        """Return the conserved total ``sum_K J_K 1^T M u_K``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Array of shape ``(1,)``
            Integral of ``u`` over the domain.
        """
        return jnp.einsum("kij,kjc->c", self._mass(s), s)

    def energy(self, s: Float[Array, "K np 1"]) -> Scalar:
        """Return ``E = (1/2) sum_K J_K u_K^T M u_K``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Scalar
            The discrete L2 energy.
        """
        return jnp.sum(_energy_terms(self._mass(s), s))

    def energy_scale(self, s: Float[Array, "K np 1"]) -> Scalar:
        """Return the sum of the magnitudes of the summands of ``energy``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Scalar
            ``(1/2) sum_K sum_ij |u_i J M_ij u_j|``.
        """
        return jnp.sum(jnp.abs(_energy_terms(self._mass(s), s)))

    def jump_dissipation(self, s: Float[Array, "K np 1"]) -> Scalar:
        """Return the semi-discrete energy rate ``-(theta/2) sum_faces int |beta.n| [u]^2``.

        Parameters
        ----------
        s : Array of shape ``(K, np, 1)``
            Nodal state.

        Returns
        -------
        Scalar
            Every face is visited from both sides, so the sum over ``(K, 3)`` carries ``theta/4``; face integrals
            use the 1D GLL mass in the face parameter times ``sJ`` (half the face length).
        """
        u_m, u_p, bn = self._traces(s)
        m1 = ReferenceInterval(self.mesh.reference.order).M.astype(s.dtype)
        jump = u_p - u_m
        quad = jnp.einsum("kfi,ij,kfj->kf", jump, m1, jump)
        return -0.25 * self.theta * jnp.sum(self.mesh.geometric["sJ"].astype(s.dtype) * jnp.abs(bn) * quad)

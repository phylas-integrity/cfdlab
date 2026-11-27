"""Euler sweep laws: the multi-D ideal-gas Euler equations in a face-normal frame.

Discretization
    None: a sweep law supplies the pointwise physical flux of ``u_t + f(u)_n = 0`` along one face normal, with
    state ``(rho, m_n, m_t..., E)`` (density, normal momentum, ``D - 1`` passively advected transverse momenta,
    total energy): ``f = (m_n, m_n v_n + p, m_t v_n, (E + p) v_n)``, ``v = m/rho``. A multi-D engine permutes
    the momenta of each axis into this frame, so every Phase 03 reconstruction and numerical flux applies to a
    multi-D face unchanged (docs/design/phase-04.md section 1, decision 1).

Design order
    Not applicable (pointwise algebra); every quantity is exact up to round-off.

AD modes
    ``jvp`` and ``vjp``: pure ``jax.numpy`` arithmetic, smooth on admissible states (``rho > 0``, ``p > 0``).

Invariants
    Eigenvalues ascending ``(v_n - c, v_n, v_n [D - 1 shear waves], v_n + c)``; Roe property
    ``sum_k alpha_k r_k = u_R - u_L`` and ``A~ (u_R - u_L) = f(u_R) - f(u_L)``; the primitive map is a bijection
    on admissible states; ``entropy`` is convex. With zero transverse momenta every method equals ``Euler1D``
    on the components ``(rho, m_n, E)``; ``pressure`` uses the operation order of ``Euler1D.pressure``
    (``(gamma - 1)(E - |m|^2/(2 rho))``), so that ``HLLC`` on such states equals ``HLLC`` on ``Euler1D``
    bitwise.

Limitations
    Ideal gas only (constant ``gamma``); no vacuum states.

References
----------
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., chapters 3 and 11.
  doi:10.1007/b79761
- Roe, P. L. (1981). Approximate Riemann solvers, parameter vectors, and difference schemes.
  doi:10.1016/0021-9991(81)90128-5
- Tadmor, E. (1987). The numerical viscosity of entropy stable schemes for systems of conservation laws.
  doi:10.1090/S0025-5718-1987-0890255-3
"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.compressible.eos import IdealGas, conserved_to_primitive, primitive_to_conserved
from cfdlab.fv.laws import AbstractGasDynamicsLaw, RoeEigensystem

# No `from __future__ import annotations`: Equinox reads AbstractVar from evaluated annotations only.
__all__ = ["AbstractEulerSweep", "EulerSweep2D", "EulerSweep3D"]


class AbstractEulerSweep(AbstractGasDynamicsLaw):
    """Abstract. Ideal-gas Euler equations in a face-normal frame with passive transverse momenta.

    ``ncomp``, ``names``, ``genuinely_nonlinear`` and ``eos`` are fixed by each final sweep law.

    Notes
    -----
    ``v_n = m_n/rho``, ``v_t = m_t/rho``, ``p = (gamma - 1)(E - |m|^2/(2 rho))``, ``c = sqrt(gamma p/rho)``,
    ``f = (m_n, m_n v_n + p, m_t v_n, (E + p) v_n)``. Roe averages with ``s_K = sqrt(rho_K)`` of every velocity
    component and of ``H = (E + p)/rho``, ``c~^2 = (gamma - 1)(H~ - |v~|^2/2)``; eigenvectors
    ``r_1 = (1, v_n - c, v_t, H - v_n c)``, ``r_2 = (1, v_n, v_t, |v|^2/2)``, shear ``r_{2+k} = (0, 0, e_k,
    v_t,k)``, ``r_last = (1, v_n + c, v_t, H + v_n c)``; with ``d = u_R - u_L``: ``alpha_{2+k} = d_{m_t,k} -
    v_t,k d_rho``, ``d_E' = d_E - sum_k alpha_{2+k} v_t,k``, ``alpha_2 = (gamma - 1)/c^2 (d_rho (H - v_n^2) +
    v_n d_{m_n} - d_E')``, ``alpha_1 = (d_rho (v_n + c) - d_{m_n} - c alpha_2)/(2 c)``, ``alpha_last = d_rho -
    alpha_1 - alpha_2`` (tilde quantities; Roe 1981, Toro 2009 chapter 11). Positive parts ``(rho, p)``; entropy
    ``eta = -rho s/(gamma - 1)``, ``s = log p - gamma log rho`` (Tadmor 1987). Primitive ``(rho, v_n, v_t, p)``.

    References
    ----------
    - Toro (2009), chapters 3 and 11. doi:10.1007/b79761
    - Roe (1981). doi:10.1016/0021-9991(81)90128-5
    - Tadmor (1987). doi:10.1090/S0025-5718-1987-0890255-3
    """

    eos: eqx.AbstractVar[IdealGas]

    def pressure(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return ``p = (gamma - 1)(E - |m|^2/(2 rho))`` (the operation order of ``Euler1D.pressure``)."""
        mom = u[..., 1:-1]
        return (self.eos.gamma - 1.0) * (u[..., -1] - 0.5 * jnp.sum(mom * mom, axis=-1) / u[..., 0])

    def sound_speed(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return ``c = sqrt(gamma p/rho)``."""
        return jnp.sqrt(self.eos.gamma * self.pressure(u) / u[..., 0])

    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``f = (m_n, m_n v_n + p, m_t v_n, (E + p) v_n)``."""
        p = self.pressure(u)
        m = u[..., 1]
        v = m / u[..., 0]
        parts = [m[..., None], (m * v + p)[..., None], u[..., 2:-1] * v[..., None], ((u[..., -1] + p) * v)[..., None]]
        return jnp.concatenate(parts, axis=-1)

    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``(v_n - c, v_n, v_n [D - 1 times], v_n + c)``."""
        v = u[..., 1] / u[..., 0]
        c = self.sound_speed(u)
        mid = jnp.broadcast_to(v[..., None], (*v.shape, self.ncomp - 2))
        return jnp.concatenate([(v - c)[..., None], mid, (v + c)[..., None]], axis=-1)

    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem:
        """Return the Roe eigensystem of Roe (1981) and Toro (2009), chapter 11, in the face frame."""
        g1 = self.eos.gamma - 1.0
        sl, sr = jnp.sqrt(u_l[..., 0]), jnp.sqrt(u_r[..., 0])
        hl = (u_l[..., -1] + self.pressure(u_l)) / u_l[..., 0]
        hr = (u_r[..., -1] + self.pressure(u_r)) / u_r[..., 0]
        # Component by component with equal shapes: XLA rewrites a division by a broadcast operand into a
        # multiplication by its reciprocal, which rounds differently from Euler1D.roe (measured: v~ differs in
        # 41 percent of 20000 draws, in the last bits), and Einfeldt speeds of HLLC must reduce to Euler1D bitwise.
        den = sl + sr
        comps = [
            (sl * (u_l[..., k] / u_l[..., 0]) + sr * (u_r[..., k] / u_r[..., 0])) / den
            for k in range(1, self.ncomp - 1)
        ]
        h = (sl * hl + sr * hr) / den
        vsq = sum((q * q for q in comps[1:]), comps[0] * comps[0])
        c = jnp.sqrt(g1 * (h - 0.5 * vsq))
        v, vt = comps[0], jnp.stack(comps[1:], axis=-1)
        d = u_r - u_l
        d_rho, d_mn, d_mt, d_e = d[..., 0], d[..., 1], d[..., 2:-1], d[..., -1]
        a_t = d_mt - vt * d_rho[..., None]
        d_e2 = d_e - jnp.sum(a_t * vt, axis=-1)
        a2 = g1 / (c * c) * (d_rho * (h - v * v) + v * d_mn - d_e2)
        a1 = (d_rho * (v + c) - d_mn - c * a2) / (2.0 * c)
        a_last = d_rho - a1 - a2
        one = jnp.ones_like(v)[..., None]
        zero = jnp.zeros_like(v)[..., None]
        r1 = jnp.concatenate([one, (v - c)[..., None], vt, (h - v * c)[..., None]], axis=-1)
        r2 = jnp.concatenate([one, v[..., None], vt, 0.5 * vsq[..., None]], axis=-1)
        r_last = jnp.concatenate([one, (v + c)[..., None], vt, (h + v * c)[..., None]], axis=-1)
        nt = self.ncomp - 3
        eye = jnp.eye(nt, dtype=v.dtype)
        shear = [
            jnp.concatenate([zero, zero, jnp.broadcast_to(eye[k], vt.shape), vt[..., k : k + 1]], axis=-1)
            for k in range(nt)
        ]
        mid = jnp.broadcast_to(v[..., None], (*v.shape, nt))
        return RoeEigensystem(
            lam=jnp.concatenate([(v - c)[..., None], v[..., None], mid, (v + c)[..., None]], axis=-1),
            alpha=jnp.concatenate([a1[..., None], a2[..., None], a_t, a_last[..., None]], axis=-1),
            r=jnp.stack([r1, r2, *shear, r_last], axis=-2),
        )

    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``(rho, v_n, v_t, p)`` through ``conserved_to_primitive``."""
        return conserved_to_primitive(self.eos, u)

    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]:
        """Return ``(rho, rho v_n, rho v_t, rho e + rho |v|^2/2)`` through ``primitive_to_conserved``."""
        return primitive_to_conserved(self.eos, w)

    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts 2"]:
        """Return ``(rho, p)``."""
        return jnp.stack([u[..., 0], self.pressure(u)], axis=-1)

    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]:
        """Return ``eta = -rho s/(gamma - 1)``, ``s = log p - gamma log rho``."""
        rho = u[..., 0]
        s = jnp.log(self.pressure(u)) - self.eos.gamma * jnp.log(rho)
        return -rho * s / (self.eos.gamma - 1.0)


class EulerSweep2D(AbstractEulerSweep):
    """Final. Two-dimensional Euler sweep law, state ``(rho, m_n, m_t, E)``.

    Parameters
    ----------
    eos : IdealGas
        Injected equation of state (its ``gamma``; no default).

    Notes
    -----
    See ``AbstractEulerSweep``; ``genuinely_nonlinear = (True, False, False, True)`` (entropy and shear waves are
    linearly degenerate).

    References
    ----------
    - Toro (2009), chapter 3. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> law = EulerSweep2D(eos=IdealGas(1.4, 1.0))
    >>> law.flux(jnp.array([1.0, 2.0, 0.5, 4.625])).tolist()
    [2.0, 5.0, 1.0, 11.25]
    """

    ncomp: ClassVar[int] = 4
    names: ClassVar[tuple[str, ...]] = ("rho", "m_n", "m_t", "E")
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (True, False, False, True)
    eos: IdealGas


class EulerSweep3D(AbstractEulerSweep):
    """Final. Three-dimensional Euler sweep law, state ``(rho, m_n, m_t1, m_t2, E)``.

    Parameters
    ----------
    eos : IdealGas
        Injected equation of state (its ``gamma``; no default).

    Notes
    -----
    See ``AbstractEulerSweep``; ``genuinely_nonlinear = (True, False, False, False, True)``.

    References
    ----------
    - Toro (2009), chapter 3. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> law = EulerSweep3D(eos=IdealGas(1.4, 1.0))
    >>> law.ncomp
    5
    """

    ncomp: ClassVar[int] = 5
    names: ClassVar[tuple[str, ...]] = ("rho", "m_n", "m_t1", "m_t2", "E")
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (True, False, False, False, True)
    eos: IdealGas

"""Numerical fluxes for 1D conservation laws: Rusanov, HLL, HLLC (Euler only) and Roe with the Harten fix.

Discretization
    A numerical flux ``F(u_L, u_R)`` approximates the flux through a face between the states ``u_L`` and
    ``u_R`` (each of shape ``(*pts, ncomp)``):

    - Rusanov: ``F = (f_L + f_R)/2 - S (u_R - u_L)/2``, ``S = max_k max(|lam_k(u_L)|, |lam_k(u_R)|)``.
    - HLL with Einfeldt speeds ``s_L = min(lam_min(u_L), lam~_min)``, ``s_R = max(lam_max(u_R),
      lam~_max)``, in the branch-free form ``F = (s_R^+ f_L - s_L^- f_R + s_L^- s_R^+ (u_R - u_L))/
      (s_R^+ - s_L^-)``, ``s_L^- = min(s_L, 0)``, ``s_R^+ = max(s_R, 0)``; ``F = (f_L + f_R)/2`` where
      the denominator vanishes (every wave speed zero).
    - HLLC (gas dynamics only, ``AbstractGasDynamicsLaw``): Einfeldt ``s_L, s_R``, contact speed
      ``s_* = (p_R - p_L + rho_L v_L (s_L - v_L) - rho_R v_R (s_R - v_R))/(rho_L (s_L - v_L) - rho_R (s_R -
      v_R))``, star states ``U_*K = rho_K (s_K - v_K)/(s_K - s_*) (1, s_*, E_K/rho_K + (s_* - v_K)(s_* +
      p_K/(rho_K (s_K - v_K))))`` and the four-branch flux of Toro (2009), chapter 10; transverse
      velocities of a sweep law pass the contact unchanged (an extra ``v_t,K`` slot in ``U_*K``).
    - Roe: ``F = (f_L + f_R)/2 - sum_k |lam~_k|_fix alpha_k r_k/2``. With ``entropy_fix = "harten"``, on
      the genuinely nonlinear fields only, ``|lam|_fix = (lam^2 + delta^2)/(2 delta)`` for ``|lam| <
      delta`` (constant ``delta``, Harten 1983); linearly degenerate fields keep ``|lam~_k|``
      (docs/decisions/fv.md (ii)).

Design order
    Not applicable (pointwise); every flux is consistent, ``F(u, u) = f(u)``.

AD modes
    ``jvp`` and ``vjp``, piecewise: ``min``, ``max``, ``abs`` and the HLLC branch selection are kinks.
    Every division in an untaken branch has a safe denominator (double ``where``), so reverse-mode
    cotangents stay finite.

Invariants
    Consistency; conservation (one flux per face); supersonic upwinding of HLL, HLLC and Roe (``F =
    f_L`` when every speed is positive); mirror symmetry for Euler and Burgers.

Limitations
    Roe is not positivity preserving (Einfeldt, Munz, Roe and Sjogreen 1991). HLLC needs an
    ``AbstractGasDynamicsLaw`` (``Euler1D`` or a sweep law). Einfeldt speeds need admissible states (``rho, p > 0``).

References
----------
- Rusanov, V. V. (1961). The calculation of the interaction of non-stationary shock waves and
  obstacles. English translation doi:10.1016/0041-5553(62)90062-9
- Einfeldt, B. (1988). On Godunov-type methods for gas dynamics. doi:10.1137/0725021
- Harten, A., Lax, P. D., and van Leer, B. (1983). On upstream differencing and Godunov-type schemes
  for hyperbolic conservation laws. doi:10.1137/1025002
- Toro, E. F., Spruce, M., and Speares, W. (1994). Restoration of the contact surface in the HLL
  Riemann solver. doi:10.1007/BF01414629
- Batten, P., Clarke, N., Lambert, C., and Causon, D. M. (1997). On the choice of wavespeeds for the
  HLLC Riemann solver. doi:10.1137/S1064827593260140
- Roe, P. L. (1981). Approximate Riemann solvers, parameter vectors, and difference schemes.
  doi:10.1016/0021-9991(81)90128-5
- Harten, A. (1983). High resolution schemes for hyperbolic conservation laws.
  doi:10.1016/0021-9991(83)90136-5
- Einfeldt, B., Munz, C. D., Roe, P. L., and Sjogreen, B. (1991). On Godunov-type methods near low
  densities. doi:10.1016/0021-9991(91)90211-3
- Toro, E. F. (2009). Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed.
  doi:10.1007/b79761
"""

import abc
from typing import Literal

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.fv.laws import AbstractConservationLaw, AbstractGasDynamicsLaw

__all__ = ["HLL", "HLLC", "AbstractNumericalFlux", "Roe", "Rusanov", "einfeldt_speeds"]


def einfeldt_speeds(
    law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
) -> tuple[Float[Array, "*pts"], Float[Array, "*pts"]]:
    """Return the Einfeldt (1988) wave-speed estimates ``(s_L, s_R)``.

    Parameters
    ----------
    law : AbstractConservationLaw
        The conservation law.
    u_l, u_r : arrays of shape ``(*pts, ncomp)``
        Left and right states.

    Returns
    -------
    tuple of arrays of shape ``(*pts,)``
        ``s_L = min(lam_min(u_L), lam~_min)`` and ``s_R = max(lam_max(u_R), lam~_max)``.

    References
    ----------
    - Einfeldt (1988). doi:10.1137/0725021
    """
    lam = law.roe(u_l, u_r).lam
    s_l = jnp.minimum(law.eigenvalues(u_l)[..., 0], lam[..., 0])
    s_r = jnp.maximum(law.eigenvalues(u_r)[..., -1], lam[..., -1])
    return s_l, s_r


def _safe(den: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
    """Return ``den`` with exact zeros replaced by 1 (safe denominator of an untaken branch)."""
    return jnp.where(den == 0.0, jnp.ones_like(den), den)


class AbstractNumericalFlux(eqx.Module):
    """Abstract. A numerical flux ``F(law, u_L, u_R)`` at faces, broadcast over the leading axes."""

    @abc.abstractmethod
    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]:
        """Return the face flux of shape ``(*pts, ncomp)``."""


class Rusanov(AbstractNumericalFlux):
    """Final. Rusanov (local Lax-Friedrichs) flux.

    Notes
    -----
    ``F = (f_L + f_R)/2 - S (u_R - u_L)/2``, ``S = max_k max(|lam_k(u_L)|, |lam_k(u_R)|)``.

    References
    ----------
    - Rusanov (1961). doi:10.1016/0041-5553(62)90062-9

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import Burgers
    >>> float(Rusanov()(Burgers(), jnp.array([2.0]), jnp.array([-1.0]))[0])
    4.25
    """

    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]:
        """Return the Rusanov flux."""
        lam_l, lam_r = jnp.abs(law.eigenvalues(u_l)), jnp.abs(law.eigenvalues(u_r))
        s = jnp.max(jnp.maximum(lam_l, lam_r), axis=-1, keepdims=True)
        return 0.5 * (law.flux(u_l) + law.flux(u_r)) - 0.5 * s * (u_r - u_l)


class HLL(AbstractNumericalFlux):
    """Final. HLL flux (Harten, Lax and van Leer 1983) with Einfeldt wave speeds.

    Notes
    -----
    ``F = (s_R^+ f_L - s_L^- f_R + s_L^- s_R^+ (u_R - u_L))/(s_R^+ - s_L^-)``; ``(f_L + f_R)/2`` where
    ``s_R^+ = s_L^- = 0``. Evaluated as ``a_L f_L - a_R f_R + s_L^- a_L (u_R - u_L)`` with
    ``a_L = s_R^+/(s_R^+ - s_L^-)``, ``a_R = s_L^-/(s_R^+ - s_L^-)`` (divide before multiplying), so that no
    intermediate product underflows for tiny states.

    References
    ----------
    - Harten, Lax and van Leer (1983). doi:10.1137/1025002
    - Einfeldt (1988). doi:10.1137/0725021

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import Burgers
    >>> float(HLL()(Burgers(), jnp.array([2.0]), jnp.array([-1.0]))[0])
    2.0
    """

    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]:
        """Return the HLL flux."""
        s_l, s_r = einfeldt_speeds(law, u_l, u_r)
        slm = jnp.minimum(s_l, 0.0)[..., None]
        srp = jnp.maximum(s_r, 0.0)[..., None]
        den = srp - slm
        f_l, f_r = law.flux(u_l), law.flux(u_r)
        # Divide before multiplying (amendment 15): forming s_R^+ f_L first underflows to a flushed subnormal for
        # tiny states (Burgers |u| < 2.8e-103 gives u * u^2/2 < 2.2e-308), which zeroed F(u, u).
        a_l = srp / _safe(den)
        a_r = slm / _safe(den)
        hll = a_l * f_l - a_r * f_r + slm * a_l * (u_r - u_l)
        return jnp.where(den == 0.0, 0.5 * (f_l + f_r), hll)


class HLLC(AbstractNumericalFlux):
    """Final. HLLC flux for the Euler equations (Toro, Spruce and Speares 1994).

    Raises
    ------
    ValueError
        At trace time, if ``law`` is not an ``AbstractGasDynamicsLaw`` (``Euler1D`` or a sweep law).

    Notes
    -----
    Einfeldt ``s_L, s_R`` (as recommended by Batten et al. 1997), contact speed ``s_*`` and star states
    of the module docstring, with the transverse velocities ``v_t,K`` carried unchanged across the contact
    for a law with transverse momenta: ``U_*K = rho_K (s_K - v_K)/(s_K - s_*) (1, s_*, v_t,K, E_K/rho_K +
    (s_* - v_K)(s_* + p_K/(rho_K (s_K - v_K))))`` (Toro 2009, chapter 10); ``F = f_L`` (``0 <= s_L``),
    ``f_L + s_L (U_*L - u_L)`` (``s_L < 0 <= s_*``), ``f_R + s_R (U_*R - u_R)`` (``s_* < 0 <= s_R``),
    ``f_R`` otherwise.

    References
    ----------
    - Toro, Spruce and Speares (1994). doi:10.1007/BF01414629
    - Batten et al. (1997). doi:10.1137/S1064827593260140
    - Toro (2009), chapter 10. doi:10.1007/b79761

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import Euler1D
    >>> u = jnp.array([1.0, 0.0, 2.5])
    >>> HLLC()(Euler1D(1.4), u, u).tolist()
    [0.0, 1.0, 0.0]
    """

    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]:
        """Return the HLLC flux."""
        if not isinstance(law, AbstractGasDynamicsLaw):
            raise ValueError(
                f"HLLC requires an Euler1D or sweep gas-dynamics law (AbstractGasDynamicsLaw), got {type(law).__name__}"
            )
        s_l, s_r = einfeldt_speeds(law, u_l, u_r)
        rl, rr = u_l[..., 0], u_r[..., 0]
        vl, vr = u_l[..., 1] / rl, u_r[..., 1] / rr
        pl, pr = law.pressure(u_l), law.pressure(u_r)
        ml, mr = rl * (s_l - vl), rr * (s_r - vr)  # mass fluxes relative to the outer waves, ml < 0 < mr
        s_star = (pr - pl + ml * vl - mr * vr) / _safe(ml - mr)

        def star(
            u: Float[Array, "*pts ncomp"],
            m: Float[Array, "*pts"],
            v: Float[Array, "*pts"],
            p: Float[Array, "*pts"],
            s: Float[Array, "*pts"],
        ) -> Float[Array, "*pts ncomp"]:
            fac = m / _safe(s - s_star)
            e = u[..., -1] / u[..., 0] + (s_star - v) * (s_star + p / _safe(m))
            # Transverse velocities u[..., 2:-1] / rho pass the contact unchanged (empty slice for Euler1D).
            parts = [jnp.ones_like(fac)[..., None], s_star[..., None], u[..., 2:-1] / u[..., :1], e[..., None]]
            return fac[..., None] * jnp.concatenate(parts, axis=-1)

        f_l, f_r = law.flux(u_l), law.flux(u_r)
        f_sl = f_l + s_l[..., None] * (star(u_l, ml, vl, pl, s_l) - u_l)
        f_sr = f_r + s_r[..., None] * (star(u_r, mr, vr, pr, s_r) - u_r)
        return jnp.where(
            (s_l >= 0.0)[..., None],
            f_l,
            jnp.where((s_star >= 0.0)[..., None], f_sl, jnp.where((s_r >= 0.0)[..., None], f_sr, f_r)),
        )


class Roe(AbstractNumericalFlux):
    """Final. Roe flux (Roe 1981) with an optional Harten (1983) entropy fix.

    Parameters
    ----------
    entropy_fix : {"none", "harten"}
        ``"harten"`` replaces ``|lam|`` by ``(lam^2 + delta^2)/(2 delta)`` for ``|lam| < delta`` on the
        genuinely nonlinear fields only.
    delta : float or None
        Constant fix width, required (``> 0``) with ``"harten"``, ``None`` with ``"none"``. The registry
        rows use 0.5 (docs/decisions/fv.md (ii)).

    Raises
    ------
    ValueError
        If ``entropy_fix`` is neither ``"none"`` nor ``"harten"``; ``"harten"`` with ``delta`` None or
        ``<= 0``; ``"none"`` with ``delta`` not None.

    Notes
    -----
    ``F = (f_L + f_R)/2 - sum_k |lam~_k|_fix alpha_k r_k/2`` with the Roe eigensystem of the law.

    References
    ----------
    - Roe (1981). doi:10.1016/0021-9991(81)90128-5
    - Harten (1983). doi:10.1016/0021-9991(83)90136-5

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from cfdlab.fv.laws import Burgers
    >>> ul, ur = jnp.array([-1.0]), jnp.array([1.0])
    >>> float(Roe("none")(Burgers(), ul, ur)[0]), float(Roe("harten", delta=0.5)(Burgers(), ul, ur)[0])
    (0.5, 0.25)
    """

    entropy_fix: Literal["none", "harten"] = eqx.field(static=True)
    delta: float | None = eqx.field(static=True)

    def __init__(self, entropy_fix: Literal["none", "harten"], delta: float | int | None = None) -> None:
        self.entropy_fix = entropy_fix
        self.delta = None if delta is None else float(delta)

    def __check_init__(self) -> None:
        """Validate the static configuration."""
        if self.entropy_fix not in ("none", "harten"):
            raise ValueError(f"Roe entropy_fix must be 'none' or 'harten', got {self.entropy_fix!r}")
        if self.entropy_fix == "harten" and (self.delta is None or not self.delta > 0.0):
            raise ValueError(f"Roe('harten') needs delta > 0, got delta={self.delta}")
        if self.entropy_fix == "none" and self.delta is not None:
            raise ValueError(f"Roe('none') takes delta=None, got delta={self.delta}")

    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]:
        """Return the Roe flux."""
        eig = law.roe(u_l, u_r)
        q = jnp.abs(eig.lam)
        if self.delta is not None:
            delta = self.delta
            gnl = jnp.asarray(law.genuinely_nonlinear, dtype=bool)
            q = jnp.where(gnl & (q < delta), (eig.lam * eig.lam + delta * delta) / (2.0 * delta), q)
        diss = jnp.einsum("...k,...kc->...c", q * eig.alpha, eig.r)
        return 0.5 * (law.flux(u_l) + law.flux(u_r)) - 0.5 * diss

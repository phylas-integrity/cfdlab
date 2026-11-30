"""Spalart-Allmaras one-equation eddy-viscosity closure (standard form, no ``f_t2``).

Discretization: none of its own. ``SpalartAllmaras`` supplies the pointwise terms of the transport equation of
the working variable ``nu~`` (``names = ("nu_tilde",)``) as written on the NASA TMR SA page:

``dnu~/dt = c_b1 S~ nu~ - c_w1 f_w (nu~ / d)^2 + (1 / sigma) div((nu + nu~) grad nu~) + (c_b2 / sigma) |grad nu~|^2``

with ``nu_t = nu~ f_v1``. The geometry (1D channel, ``rans/channel1d.py``) owns the spatial discretization.

Design order: not applicable (pointwise algebra, exact up to round-off).

AD modes: forward and reverse, differentiable in ``q``, ``grad_u_sq``, ``d`` and the coefficient PyTree away
from three switches on which no derivative is claimed: the ``r = 10`` tie of ``r = min(..., 10)``
(docs/design/phase-10.md section 6), the TMR ``S~`` guard (``S_bar < -c_2 S``, never reached in the channel,
section 3.2 A4) and the ``chi > 0`` switch of ``f_v1`` (``nu~ = 0`` is the wall value). ``S = sqrt(grad_u_sq)``
is not differentiable at ``grad_u_sq = 0``; the channel has no node there (section 2.2).

Invariants: ``nu~ = 0`` gives ``nu_t = 0``, ``P - D = 0`` and a zero cross term exactly (the laminar limit of
section 7.1, the wall value); ``f_v1`` is evaluated divide first, ``1 / (1 + (c_v1 / chi)^3)``, so near-wall
``nu_t ~ nu~^4`` does not underflow through ``chi^3``. Without shear every source term scales as ``d^-2``
(``r = 1 / f_v2`` is independent of ``d``), so the homogeneous limit ``d -> inf`` has rates 0: SA has no
homogeneous decay and no decay row (section 3.2).

Limitations: standard SA only (no ``f_t2`` trip term, no negative-``nu~`` SA-neg branch: ``nu~ < 0`` gives
``f_v1 = 0``); the sources need ``d > 0`` (walls are Dirichlet ``nu~ = 0`` and are not evaluated); the guard
constants ``c_2 = 0.7``, ``c_3 = 0.9`` are fixed, not coefficients.

References
----------
- Spalart, P. R. and Allmaras, S. R. (1992). A one-equation turbulence model for aerodynamic flows. AIAA paper
  92-0439. doi:10.2514/6.1992-439
- NASA Langley Turbulence Modeling Resource, "The Spalart-Allmaras turbulence model", standard SA and the
  ``S_tilde`` modification (``c_2 = 0.7``, ``c_3 = 0.9``). https://turbmodels.larc.nasa.gov/spalart.html
"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.turbulence.rans.base import AbstractRANSClosure

__all__ = ["SACoefficients", "SpalartAllmaras"]

_C2 = 0.7  # TMR S~ guard, alt text "c_2=0.7"
_C3 = 0.9  # TMR S~ guard, alt text "c_3=0.9"
_R_MAX = 10.0  # r = min(nu~ / (S~ kappa^2 d^2), 10)


class SACoefficients(eqx.Module):
    """Spalart-Allmaras constants as scalar float arrays, named as on the TMR SA page.

    Attributes
    ----------
    c_b1, sigma, c_b2, kappa, c_w2, c_w3, c_v1 : Array
        Model constants (0-d). Defaults from ``SpalartAllmaras.default_coefficients``: 0.1355, 2/3, 0.622,
        0.41, 0.3, 2, 7.1.

    Notes
    -----
    ``c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma`` is derived (``c_w1`` property), so gradients with respect to
    the constants carry its dependence.
    """

    c_b1: Float[Array, ""]
    sigma: Float[Array, ""]
    c_b2: Float[Array, ""]
    kappa: Float[Array, ""]
    c_w2: Float[Array, ""]
    c_w3: Float[Array, ""]
    c_v1: Float[Array, ""]

    @property
    def c_w1(self) -> Float[Array, ""]:
        """Return ``c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma``."""
        return self.c_b1 / (self.kappa * self.kappa) + (1.0 + self.c_b2) / self.sigma


def _check_q(q: Array, name: str) -> None:
    if q.ndim < 1 or q.shape[0] != 1:
        raise ValueError(f"{name} must have leading axis of length 1 (names = ('nu_tilde',)), got shape {q.shape}")


def _as_coeffs(c: eqx.Module) -> SACoefficients:
    if not isinstance(c, SACoefficients):
        raise ValueError(f"c must be SACoefficients, got {type(c).__name__}")
    return c


def _fv1(chi: Array, c: SACoefficients) -> Array:
    """``f_v1 = 1 / (1 + (c_v1 / chi)^3)`` for ``chi > 0``, else 0 (divide first; section 2.1)."""
    pos = chi > 0
    safe = jnp.where(pos, chi, jnp.ones_like(chi))
    ratio = c.c_v1 / safe
    return jnp.where(pos, 1.0 / (1.0 + ratio * ratio * ratio), jnp.zeros_like(chi))


class SpalartAllmaras(AbstractRANSClosure):
    """Standard Spalart-Allmaras closure (no ``f_t2``), final implementation of ``AbstractRANSClosure``.

    Notes
    -----
    With ``chi = nu~ / nu`` and ``S = sqrt(grad_u_sq)`` (TMR SA page, standard model):

    - ``f_v1 = chi^3 / (chi^3 + c_v1^3)``, ``nu_t = nu~ f_v1``;
    - ``f_v2 = 1 - chi / (1 + chi f_v1)``, ``S_bar = nu~ f_v2 / (kappa^2 d^2)``;
    - ``S~ = S + S_bar`` if ``S_bar >= -c_2 S``, else ``S~ = S + S (c_2^2 S + c_3 S_bar) / ((c_3 - 2 c_2) S -
      S_bar)`` (TMR guard, ``c_2 = 0.7``, ``c_3 = 0.9``);
    - ``r = min(nu~ / (S~ kappa^2 d^2), 10)`` (``r = 10`` where ``S~ <= 0``), ``g = r + c_w2 (r^6 - r)``,
      ``f_w = g ((1 + c_w3^6) / (g^6 + c_w3^6))^(1/6)``;
    - ``P - D = c_b1 S~ nu~ - c_w1 f_w (nu~ / d)^2``, diffusivity ``(nu + nu~) / sigma``, cross term
      ``c_b2 |grad nu~|^2 / sigma``.

    At ``r = 1`` (log layer, ``nu~ = kappa u_tau y``) ``f_w = 1`` and ``P - D`` reduces to
    ``-(1 + c_b2) nu~^2 / (sigma d^2)``, which balances the diffusion and cross terms; this is the calibration
    that defines ``c_w1``.
    """

    names: ClassVar[tuple[str, ...]] = ("nu_tilde",)

    def default_coefficients(self) -> SACoefficients:
        """Return the TMR SA constants.

        Returns
        -------
        SACoefficients
            ``c_b1 = 0.1355``, ``sigma = 2/3``, ``c_b2 = 0.622``, ``kappa = 0.41``, ``c_w2 = 0.3``,
            ``c_w3 = 2``, ``c_v1 = 7.1`` (0-d arrays of the default float dtype).
        """
        a = jnp.asarray
        return SACoefficients(
            c_b1=a(0.1355), sigma=a(2.0 / 3.0), c_b2=a(0.622), kappa=a(0.41), c_w2=a(0.3), c_w3=a(2.0), c_v1=a(7.1)
        )

    def eddy_viscosity(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, "*pts"]:
        """Return ``nu_t = nu~ f_v1``, exactly 0 where ``nu~ <= 0``.

        Parameters
        ----------
        q : Array
            ``nu~`` with leading axis of length 1.
        grad_u_sq : Array
            Squared mean velocity gradient (unused).
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            ``SACoefficients``.

        Returns
        -------
        Array
            ``nu_t`` per point.

        Raises
        ------
        ValueError
            If the leading axis of ``q`` is not of length 1 or ``c`` is not ``SACoefficients``.
        """
        _check_q(q, "q")
        k = _as_coeffs(c)
        nut = q[0]
        return nut * _fv1(nut / nu, k)

    def sources(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``P - D = c_b1 S~ nu~ - c_w1 f_w (nu~ / d)^2``.

        Parameters
        ----------
        q : Array
            ``nu~`` with leading axis of length 1.
        grad_u_sq : Array
            Squared mean velocity gradient ``S^2``.
        d : Array
            Wall distance, ``d > 0``.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            ``SACoefficients``.

        Returns
        -------
        Array
            Source of shape ``q.shape``.

        Raises
        ------
        ValueError
            If the leading axis of ``q`` is not of length 1 or ``c`` is not ``SACoefficients``.
        """
        _check_q(q, "q")
        k = _as_coeffs(c)
        nut = q[0]
        chi = nut / nu
        fv1 = _fv1(chi, k)
        fv2 = 1.0 - chi / (1.0 + chi * fv1)
        kd2 = k.kappa * k.kappa * d * d
        s = jnp.sqrt(grad_u_sq)
        sbar = nut * fv2 / kd2
        guard = sbar < -_C2 * s
        den = jnp.where(guard, (_C3 - 2.0 * _C2) * s - sbar, jnp.ones_like(s))
        st = jnp.where(guard, s + s * (_C2 * _C2 * s + _C3 * sbar) / den, s + sbar)
        pos = st > 0
        r_raw = nut / jnp.where(pos, st * kd2, jnp.ones_like(st))
        r = jnp.where(pos & (r_raw < _R_MAX), r_raw, jnp.full_like(r_raw, _R_MAX))
        g = r + k.c_w2 * (r**6 - r)
        cw3_6 = k.c_w3**6
        fw = g * ((1.0 + cw3_6) / (g**6 + cw3_6)) ** (1.0 / 6.0)
        ratio = nut / d
        return (k.c_b1 * st * nut - k.c_w1 * fw * ratio * ratio)[None]

    def diffusivities(
        self,
        q: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return the SA diffusivity ``(nu + nu~) / sigma`` (no ``f_v1``: SA diffuses with ``nu~`` itself).

        Parameters
        ----------
        q : Array
            ``nu~`` with leading axis of length 1.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            ``SACoefficients``.

        Returns
        -------
        Array
            Diffusivity of shape ``q.shape``.

        Raises
        ------
        ValueError
            If the leading axis of ``q`` is not of length 1 or ``c`` is not ``SACoefficients``.
        """
        _check_q(q, "q")
        k = _as_coeffs(c)
        return (nu + q) / k.sigma

    def cross_terms(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``c_b2 |grad nu~|^2 / sigma``.

        Parameters
        ----------
        q : Array
            ``nu~`` with leading axis of length 1.
        dq : Array
            Wall-normal derivative of ``nu~``, same shape as ``q``.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : eqx.Module
            ``SACoefficients``.

        Returns
        -------
        Array
            Cross term of shape ``q.shape``.

        Raises
        ------
        ValueError
            If the leading axis of ``q`` is not of length 1 or ``c`` is not ``SACoefficients``.
        """
        _check_q(q, "q")  # dq has the shape of q (jaxtyping "nvar *pts")
        k = _as_coeffs(c)
        return k.c_b2 / k.sigma * dq * dq

    def homogeneous_rates(self, q: Float[Array, " nvar"], c: eqx.Module) -> Float[Array, " nvar"]:
        """Return the homogeneous rates, identically 0 for SA.

        Parameters
        ----------
        q : Array
            ``nu~`` at one point, shape ``(1,)``.
        c : eqx.Module
            ``SACoefficients``.

        Returns
        -------
        Array
            Zeros of shape ``(1,)``.

        Raises
        ------
        ValueError
            If ``q`` is not of shape ``(1,)`` or ``c`` is not ``SACoefficients``.

        Notes
        -----
        With ``grad u = 0``, ``S~ = S_bar ~ d^-2`` and ``r = 1 / f_v2`` (or 10) is independent of ``d``, so both
        ``c_b1 S~ nu~`` and ``c_w1 f_w (nu~ / d)^2`` scale as ``d^-2`` and vanish as ``d -> inf``.
        """
        _check_q(q, "q")
        _as_coeffs(c)
        return jnp.zeros_like(q)

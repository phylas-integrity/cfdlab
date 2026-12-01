"""Menter 1994 shear-stress-transport (SST) k-omega closure, pointwise terms.

Discretization
    None of its own: pointwise terms of the ``k``, ``omega`` transport equations, composed with a geometry by the
    final models (``SSTDecay`` in homogeneous decay, ``SSTChannel1D`` in the channel). Standard SST as printed on
    the NASA TMR SST page (Menter 1994), with the production terms of contract section 3.2 (A3)::

        nu_t   = a_1 k / max(a_1 omega, S F2),            S = sqrt(grad_u_sq)
        dk/dt  = P_k - beta_star k omega + div((nu + sigma_k nu_t) grad k),          P_k = nu_t S^2
        dw/dt  = gamma S^2 - beta omega^2 + div((nu + sigma_w nu_t) grad omega)
                 + 2 (1 - F1) sigma_w2 grad k . grad omega / omega
        F1     = tanh(arg1^4),  arg1 = min(max(sqrt(k) / (beta_star omega d), 500 nu / (d^2 omega)),
                                           4 sigma_w2 k / (CD_kw d^2))
        CD_kw  = max(2 sigma_w2 grad k . grad omega / omega, 1e-20)
        F2     = tanh(arg2^2),  arg2 = max(2 sqrt(k) / (beta_star omega d), 500 nu / (d^2 omega))

    Every blended constant is ``phi = F1 phi_1 + (1 - F1) phi_2`` with ``gamma_i = beta_i / beta_star -
    sigma_wi kappa^2 / sqrt(beta_star)``. The diffusivity is multiplicative, ``nu + sigma nu_t`` (``sigma_k1 =
    0.85``), not the ``nu + nu_t / sigma`` of the base docstring (amendment 2). ``blend = "wall"`` computes ``F1``
    from the wall distance; ``"inner"`` and ``"outer"`` fix ``F1 = 1`` and ``F1 = 0``. ``F2`` always follows the
    wall distance (``d = inf`` gives ``F2 = 0`` and ``nu_t = k / omega``).
Design order
    Not applicable (pointwise algebra).
AD modes
    Pure ``jnp``; ``jvp``, reverse mode and ``vmap`` in ``q``, ``dq`` and the coefficient PyTree, away from the
    ties of the four model-defining ``max`` / ``min`` operations (``CD_kw`` floor, ``arg1``, ``arg2``, stress
    limiter; contract section 6). ``S`` uses a guarded square root, so ``grad_u_sq = 0`` gives finite (zero)
    derivatives in ``grad_u_sq``; no derivative is claimed there. ``sqrt(k)`` is guarded at ``k = 0`` exactly
    (value 0, derivative 0 instead of ``0 * inf = NaN``), so the Newton Jacobian of the channel ``k = 0`` limit
    state is finite (step 8); values and derivatives at ``k != 0`` are unchanged, and no derivative is claimed at
    ``k = 0``.
Invariants
    ``k = 0`` gives ``nu_t = 0`` and a zero ``k`` source exactly (the channel ``limits`` spec of section 7.1);
    at ``d = inf``, ``grad_u_sq = 0`` the ``"wall"`` sources equal ``homogeneous_rates`` (``F1 = 0``).
Limitations
    1D wall-normal gradients (``dq`` is ``d q / dy``; ``grad k . grad omega = dk dw``); ``S`` is the shear rate
    ``|dU/dy|`` (equal to the vorticity magnitude in the channel). No production limiter, no SST-2003 or
    sustaining terms. ``"wall"`` ``sources`` and ``diffusivities`` need ``dq`` and ``diffusivities`` always needs
    ``grad_u_sq`` (amendments 2 and 3, keyword-only extensions of the base signatures).

References
----------
- Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for engineering applications. AIAA J.
  32(8), 1598-1605. doi:10.2514/3.12149
- NASA Langley Turbulence Modeling Resource, "The Menter Shear Stress Transport Turbulence Model",
  https://turbmodels.larc.nasa.gov/sst.html (constants and the standard form).
"""

from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.turbulence.rans.base import AbstractRANSClosure

__all__ = ["KOmegaSST", "SSTCoefficients"]

_BLENDS: tuple[str, ...] = ("wall", "inner", "outer")
_CD_FLOOR = 1e-20  # Menter 1994: lower bound of CD_kw (a model constant, not a tolerance)


def _sqrt_k(k: Float[Array, "*pts"]) -> Float[Array, "*pts"]:
    """``sqrt(k)`` with a zero derivative at ``k = 0`` exactly (double ``jnp.where``; ``k != 0`` unchanged)."""
    zero = k == 0
    return jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, k)))


def _float_scalar(x: float | int | Array) -> Array:
    """Return ``x`` as a 0-d float array; integer input is coerced with ``float()`` (section 2.1 int rule)."""
    a = jnp.asarray(x)
    if jnp.issubdtype(a.dtype, jnp.floating):
        return a
    return jnp.asarray(float(a))


class SSTCoefficients(eqx.Module):
    """SST closure constants (Menter 1994, TMR SST page), one 0-d float array per constant.

    Notes
    -----
    Set 1 (inner, ``F1 = 1``): ``sigma_k1, sigma_w1, beta_1``; set 2 (outer): ``sigma_k2, sigma_w2, beta_2``;
    shared: ``beta_star, kappa, a_1``. ``gamma_i = beta_i / beta_star - sigma_wi kappa^2 / sqrt(beta_star)``.
    """

    sigma_k1: Float[Array, ""] = eqx.field(converter=_float_scalar)
    sigma_w1: Float[Array, ""] = eqx.field(converter=_float_scalar)
    beta_1: Float[Array, ""] = eqx.field(converter=_float_scalar)
    sigma_k2: Float[Array, ""] = eqx.field(converter=_float_scalar)
    sigma_w2: Float[Array, ""] = eqx.field(converter=_float_scalar)
    beta_2: Float[Array, ""] = eqx.field(converter=_float_scalar)
    beta_star: Float[Array, ""] = eqx.field(converter=_float_scalar)
    kappa: Float[Array, ""] = eqx.field(converter=_float_scalar)
    a_1: Float[Array, ""] = eqx.field(converter=_float_scalar)

    def gamma_1(self) -> Float[Array, ""]:
        """Return ``gamma_1 = beta_1 / beta_star - sigma_w1 kappa^2 / sqrt(beta_star)``."""
        return self.beta_1 / self.beta_star - self.sigma_w1 * self.kappa**2 / jnp.sqrt(self.beta_star)

    def gamma_2(self) -> Float[Array, ""]:
        """Return ``gamma_2 = beta_2 / beta_star - sigma_w2 kappa^2 / sqrt(beta_star)``."""
        return self.beta_2 / self.beta_star - self.sigma_w2 * self.kappa**2 / jnp.sqrt(self.beta_star)


def _as_sst(c: eqx.Module) -> SSTCoefficients:
    """Return ``c`` narrowed to ``SSTCoefficients`` (the base signatures take any ``eqx.Module``)."""
    if not isinstance(c, SSTCoefficients):
        raise TypeError(f"KOmegaSST needs SSTCoefficients, got {type(c).__name__}")
    return c


def _mix(f1: Float[Array, "*pts"], a: Float[Array, ""], b: Float[Array, ""]) -> Float[Array, "*pts"]:
    """Return the blended constant ``F1 a + (1 - F1) b``."""
    return f1 * a + (1.0 - f1) * b


class KOmegaSST(AbstractRANSClosure):
    """Menter 1994 SST k-omega closure (final; implements ``AbstractRANSClosure``).

    Parameters
    ----------
    blend : {"wall", "inner", "outer"}
        ``"wall"`` computes ``F1`` from the wall distance (Menter 1994); ``"inner"`` and ``"outer"`` fix
        ``F1 = 1`` (k-omega set) and ``F1 = 0`` (transformed k-epsilon set). The decay row uses ``"outer"``.

    Raises
    ------
    ValueError
        If ``blend`` is not one of the three modes.

    Notes
    -----
    Equations in the module docstring. ``sources`` and ``diffusivities`` take keyword-only ``dq`` (needed by
    ``"wall"``) and ``diffusivities`` takes keyword-only ``grad_u_sq`` (always needed: the diffusion uses the
    limited ``nu_t``), Phase 10 amendments 2 and 3. Homogeneous rates ``(-beta_star k omega, -beta omega^2)``
    with ``beta = beta_1`` (inner) or ``beta_2`` (outer, and wall since ``d = inf`` gives ``F1 = 0``).

    References
    ----------
    - Menter, F. R. (1994). AIAA J. 32(8), 1598-1605. doi:10.2514/3.12149
    """

    names: ClassVar[tuple[str, ...]] = ("k", "omega")
    # A plain ``str`` (not a Literal) so an invalid mode reaches the ValueError of ``__check_init__``.
    blend: str = eqx.field(static=True, default="wall")

    def __check_init__(self) -> None:
        """Raise ``ValueError`` unless ``blend`` is ``"wall"``, ``"inner"`` or ``"outer"``."""
        if self.blend not in _BLENDS:
            raise ValueError(f"blend must be one of {_BLENDS}, got {self.blend!r}")

    def default_coefficients(self) -> SSTCoefficients:
        """Return the TMR SST constants (Menter 1994).

        Returns
        -------
        SSTCoefficients
            ``sigma_k1 = 0.85, sigma_w1 = 0.5, beta_1 = 0.075, sigma_k2 = 1.0, sigma_w2 = 0.856,
            beta_2 = 0.0828, beta_star = 0.09, kappa = 0.41, a_1 = 0.31``.
        """
        return SSTCoefficients(
            sigma_k1=jnp.asarray(0.85),
            sigma_w1=jnp.asarray(0.5),
            beta_1=jnp.asarray(0.075),
            sigma_k2=jnp.asarray(1.0),
            sigma_w2=jnp.asarray(0.856),
            beta_2=jnp.asarray(0.0828),
            beta_star=jnp.asarray(0.09),
            kappa=jnp.asarray(0.41),
            a_1=jnp.asarray(0.31),
        )

    def _f2(
        self, q: Float[Array, " nvar *pts"], d: Float[Array, "*pts"], nu: Float[Array, ""], c: SSTCoefficients
    ) -> Float[Array, "*pts"]:
        k, w = q[0], q[1]
        arg2 = jnp.maximum(2.0 * _sqrt_k(k) / (c.beta_star * w * d), 500.0 * nu / (d**2 * w))
        return jnp.tanh(arg2**2)

    def _f1(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"] | None,
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: SSTCoefficients,
    ) -> Float[Array, "*pts"]:
        if self.blend == "inner":
            return jnp.ones_like(q[0])
        if self.blend == "outer":
            return jnp.zeros_like(q[0])
        if dq is None:
            raise ValueError('blend="wall" needs the wall-normal gradients dq (Phase 10 amendment 2)')
        k, w = q[0], q[1]
        cd = jnp.maximum(2.0 * c.sigma_w2 * dq[0] * dq[1] / w, _CD_FLOOR)
        inner = jnp.maximum(_sqrt_k(k) / (c.beta_star * w * d), 500.0 * nu / (d**2 * w))
        arg1 = jnp.minimum(inner, 4.0 * c.sigma_w2 * k / (cd * d**2))
        return jnp.tanh(arg1**4)

    def blending(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: SSTCoefficients,
    ) -> tuple[Float[Array, "*pts"], Float[Array, "*pts"]]:
        """Return the blending functions ``(F1, F2)`` (Menter 1994; Phase 10 amendment 2).

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        dq : Array
            Wall-normal derivatives ``(dk/dy, domega/dy)``; ignored by ``"inner"`` and ``"outer"``.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : SSTCoefficients
            Coefficient set.

        Returns
        -------
        tuple of Array
            ``F1`` (from the wall distance for ``"wall"``, else the fixed 1 or 0) and ``F2`` (always from the
            wall distance).
        """
        return self._f1(q, dq, d, nu, c), self._f2(q, d, nu, c)

    def eddy_viscosity(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, "*pts"]:
        """Return the limited eddy viscosity ``nu_t = a_1 k / max(a_1 omega, S F2)``, ``S = sqrt(grad_u_sq)``.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        grad_u_sq : Array
            ``(dU/dy)^2``.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set, an ``SSTCoefficients`` (``TypeError`` otherwise).

        Returns
        -------
        Array
            ``nu_t`` per point.
        """
        c = _as_sst(c)
        pos = grad_u_sq > 0
        s = jnp.where(pos, jnp.sqrt(jnp.where(pos, grad_u_sq, 1.0)), 0.0)
        return c.a_1 * q[0] / jnp.maximum(c.a_1 * q[1], s * self._f2(q, d, nu, c))

    def sources(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
        *,
        dq: Float[Array, " nvar *pts"] | None = None,
    ) -> Float[Array, " nvar *pts"]:
        """Return production minus destruction ``(nu_t S^2 - beta_star k omega, gamma S^2 - beta omega^2)``.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        grad_u_sq : Array
            ``(dU/dy)^2 = S^2``.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set, an ``SSTCoefficients`` (``TypeError`` otherwise).
        dq : Array, optional
            Wall-normal derivatives of ``(k, omega)``; required by ``"wall"`` (keyword only, amendment 2).

        Returns
        -------
        Array
            Source of ``k`` and ``omega`` per point, ``gamma`` and ``beta`` blended with ``F1``.

        Raises
        ------
        ValueError
            If ``blend = "wall"`` and ``dq`` is missing.
        """
        c = _as_sst(c)
        f1 = self._f1(q, dq, d, nu, c)
        k, w = q[0], q[1]
        p_k = self.eddy_viscosity(q, grad_u_sq, d, nu, c) * grad_u_sq
        src_k = p_k - c.beta_star * k * w
        src_w = _mix(f1, c.gamma_1(), c.gamma_2()) * grad_u_sq - _mix(f1, c.beta_1, c.beta_2) * w**2
        return jnp.stack([src_k, src_w])

    def diffusivities(
        self,
        q: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
        *,
        dq: Float[Array, " nvar *pts"] | None = None,
        grad_u_sq: Float[Array, "*pts"] | None = None,
    ) -> Float[Array, " nvar *pts"]:
        """Return the multiplicative diffusivities ``(nu + sigma_k nu_t, nu + sigma_w nu_t)`` (Menter 1994).

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set, an ``SSTCoefficients`` (``TypeError`` otherwise).
        dq : Array, optional
            Wall-normal derivatives of ``(k, omega)``; required by ``"wall"`` (amendment 2).
        grad_u_sq : Array, optional
            ``(dU/dy)^2`` for the limited ``nu_t``; required in every blend (amendment 3).

        Returns
        -------
        Array
            Diffusivity of ``k`` and ``omega`` per point, ``sigma`` blended with ``F1``.

        Raises
        ------
        ValueError
            If ``grad_u_sq`` is missing, or ``blend = "wall"`` and ``dq`` is missing.
        """
        c = _as_sst(c)
        if grad_u_sq is None:
            raise ValueError("SST diffusivities need grad_u_sq for the limited nu_t (Phase 10 amendment 3)")
        f1 = self._f1(q, dq, d, nu, c)
        nu_t = self.eddy_viscosity(q, grad_u_sq, d, nu, c)
        return jnp.stack([nu + _mix(f1, c.sigma_k1, c.sigma_k2) * nu_t, nu + _mix(f1, c.sigma_w1, c.sigma_w2) * nu_t])

    def cross_terms(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``(0, 2 (1 - F1) sigma_w2 dk domega / omega)``, the SST cross diffusion.

        Parameters
        ----------
        q : Array
            ``(k, omega)`` per point.
        dq : Array
            Wall-normal derivatives of ``(k, omega)``.
        d : Array
            Wall distance.
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            Coefficient set, an ``SSTCoefficients`` (``TypeError`` otherwise).

        Returns
        -------
        Array
            Cross term per variable (``k`` has none).
        """
        c = _as_sst(c)
        f1 = self._f1(q, dq, d, nu, c)
        cd = 2.0 * (1.0 - f1) * c.sigma_w2 * dq[0] * dq[1] / q[1]
        return jnp.stack([jnp.zeros_like(cd), cd])

    def homogeneous_rates(self, q: Float[Array, " nvar"], c: eqx.Module) -> Float[Array, " nvar"]:
        """Return the decay rates ``(-beta_star k omega, -beta omega^2)`` (``d = inf``, no shear).

        Parameters
        ----------
        q : Array
            ``(k, omega)`` at one point.
        c : eqx.Module
            Coefficient set, an ``SSTCoefficients`` (``TypeError`` otherwise).

        Returns
        -------
        Array
            ``beta = beta_1`` for ``"inner"``, ``beta_2`` for ``"outer"`` and ``"wall"`` (``F1 = 0`` at ``d = inf``).
        """
        c = _as_sst(c)
        k, w = q[0], q[1]
        beta = c.beta_1 if self.blend == "inner" else c.beta_2
        return jnp.stack([-(c.beta_star * k * w), -(beta * w**2)])

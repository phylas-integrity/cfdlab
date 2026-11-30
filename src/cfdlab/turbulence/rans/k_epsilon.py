"""Standard k-epsilon eddy-viscosity closure (Launder and Spalding 1974).

Discretization: none of its own; the closure is pointwise. Final models (``rans/decay.py``) own the time and
space discretization (docs/design/phase-10.md section 1, decision 1).

Equations (Pope 2000 section 10.4, ``S^2 = grad_u_sq``):

- ``nu_t = C_mu k^2 / eps``, production ``P = nu_t S^2``;
- ``Dk/Dt = div((nu + nu_t / sigma_k) grad k) + P - eps``;
- ``Deps/Dt = div((nu + nu_t / sigma_e) grad eps) + C_e1 P eps / k - C_e2 eps^2 / k``;
- homogeneous decay (``S = 0``, no gradients): ``(dk/dt, deps/dt) = (-eps, -C_e2 eps^2 / k)``, with the power-law
  solution ``k = k0 (1 + t / t0)^(-n)``, ``n = 1 / (C_e2 - 1)``, ``t0 = n k0 / eps0``.

Design order: not applicable (pointwise algebra, exact up to round-off).

AD modes: smooth for ``k, eps > 0`` in both ``q`` and the coefficient PyTree ``c``; forward and reverse mode,
no ``min`` / ``max`` anywhere. The wall distance ``d`` and the gradient ``dq`` are unused (no wall terms, no cross
diffusion).

Invariants: none claimed by the closure. ``KEpsilon`` claims no ``limits`` (section 7.1): it has no laminar fixed
point, since ``k = 0`` with ``eps > 0`` drives ``k`` negative and ``eps = 0`` makes ``nu_t`` the indeterminate
``0 / 0``.

Limitations: high-Reynolds-number form; it needs wall functions or damping functions to be integrated to a wall,
so no k-epsilon channel exists in Phase 10 (section 16 Q2). Inputs must satisfy ``k > 0`` and ``eps > 0``; nothing
guards ``k = 0`` or ``eps = 0``. Coefficient value checks run only on concrete (non-traced) values.

References
----------
- Launder, B. E. and Spalding, D. B. (1974). The numerical computation of turbulent flows. Computer Methods in
  Applied Mechanics and Engineering 3, 269-289. doi:10.1016/0045-7825(74)90029-2
- Pope, S. B. (2000). Turbulent Flows, section 10.4. Cambridge University Press. doi:10.1017/CBO9780511840531
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from cfdlab.turbulence.rans.base import AbstractRANSClosure

__all__ = ["KEpsilon", "KEpsilonCoefficients"]

_POSITIVE = ("C_mu", "C_e1", "sigma_k", "sigma_e")


def _as_float(x: float | int | Float[Array, ""]) -> Float[Array, ""]:
    """Coerce a Python number with ``float()`` (weakly typed 0-d array); pass arrays through unchanged."""
    if isinstance(x, (int, float)):
        return jnp.asarray(float(x))
    return jnp.asarray(x)


class KEpsilonCoefficients(eqx.Module):
    """Coefficients of the standard k-epsilon closure, one 0-d float array per constant.

    Parameters
    ----------
    C_mu, C_e1, C_e2, sigma_k, sigma_e : float, int or Array
        The constants of Launder and Spalding 1974 (names as in Pope 2000 eq. 10.53).

    Raises
    ------
    ValueError
        For concrete values, unless ``C_mu, C_e1, sigma_k, sigma_e > 0`` and
        ``C_e2 > 1`` (the decay exponent ``1 / (C_e2 - 1)`` is finite and positive).

    Notes
    -----
    The fields are differentiable data (contract section 2.2: ``params["coeffs"]``), not static configuration;
    traced values skip the value checks so ``jax.grad`` and ``jax.jit`` can rebuild the Module.
    """

    C_mu: Float[Array, ""] = eqx.field(converter=_as_float)
    C_e1: Float[Array, ""] = eqx.field(converter=_as_float)
    C_e2: Float[Array, ""] = eqx.field(converter=_as_float)
    sigma_k: Float[Array, ""] = eqx.field(converter=_as_float)
    sigma_e: Float[Array, ""] = eqx.field(converter=_as_float)

    def __check_init__(self) -> None:
        """Raise ValueError for a concrete coefficient outside its range."""
        for name in (*_POSITIVE, "C_e2"):
            v = getattr(self, name)
            try:
                value = float(v)
            except jax.errors.ConcretizationTypeError:  # traced inside jit / grad: no value check
                continue
            bound = 1.0 if name == "C_e2" else 0.0
            if not value > bound:
                raise ValueError(f"{name} must be > {bound}, got {value}")


class KEpsilon(AbstractRANSClosure):
    """Standard k-epsilon closure (final; implements ``AbstractRANSClosure``), variables ``("k", "epsilon")``.

    Notes
    -----
    ``nu_t = C_mu k (k / eps)`` (divide before multiply), ``P = nu_t S^2``, sources ``(P - eps,
    (eps / k)(C_e1 P - C_e2 eps))``, diffusivities ``(nu + nu_t / sigma_k, nu + nu_t / sigma_e)``, no cross term,
    homogeneous rates ``(-eps, -C_e2 eps (eps / k))``. Coefficients are cast to the dtype of ``q`` so float32
    input stays float32.

    References
    ----------
    - Launder and Spalding (1974). doi:10.1016/0045-7825(74)90029-2
    - Pope (2000), section 10.4. doi:10.1017/CBO9780511840531
    """

    names: ClassVar[tuple[str, ...]] = ("k", "epsilon")

    def default_coefficients(self) -> KEpsilonCoefficients:
        """Return ``C_mu = 0.09, C_e1 = 1.44, C_e2 = 1.92, sigma_k = 1.0, sigma_e = 1.3`` (Launder and Spalding 1974).

        Returns
        -------
        KEpsilonCoefficients
            The published standard constants.
        """
        return KEpsilonCoefficients(C_mu=0.09, C_e1=1.44, C_e2=1.92, sigma_k=1.0, sigma_e=1.3)

    def eddy_viscosity(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, "*pts"]:
        """Return ``nu_t = C_mu k^2 / eps``, evaluated as ``C_mu k (k / eps)``.

        Parameters
        ----------
        q : Array
            ``(k, eps)`` on the leading axis.
        grad_u_sq : Array
            Squared mean velocity gradient (unused).
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : eqx.Module
            A ``KEpsilonCoefficients``.

        Returns
        -------
        Array
            ``nu_t`` per point.
        """
        cm = _coeffs(c, q.dtype)[0]
        return cm * q[0] * (q[0] / q[1])

    def sources(
        self,
        q: Float[Array, " nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``(P - eps, C_e1 P eps / k - C_e2 eps^2 / k)`` with ``P = nu_t S^2``.

        Parameters
        ----------
        q : Array
            ``(k, eps)`` on the leading axis.
        grad_u_sq : Array
            ``S^2 = (dU/dy)^2``.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : eqx.Module
            A ``KEpsilonCoefficients``.

        Returns
        -------
        Array
            Production minus destruction, shape of ``q``.
        """
        _, c1, c2, _, _ = _coeffs(c, q.dtype)
        k, eps = q[0], q[1]
        prod = self.eddy_viscosity(q, grad_u_sq, d, nu, c) * grad_u_sq
        return jnp.stack([prod - eps, (eps / k) * (c1 * prod - c2 * eps)])

    def diffusivities(
        self,
        q: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return ``(nu + nu_t / sigma_k, nu + nu_t / sigma_e)``.

        Parameters
        ----------
        q : Array
            ``(k, eps)`` on the leading axis.
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (0-d).
        c : eqx.Module
            A ``KEpsilonCoefficients``.

        Returns
        -------
        Array
            Effective diffusivity per variable, shape of ``q``.
        """
        _, _, _, sk, se = _coeffs(c, q.dtype)
        nu_t = self.eddy_viscosity(q, d, d, nu, c)
        nu_q = jnp.asarray(nu, q.dtype)
        return jnp.stack([nu_q + nu_t / sk, nu_q + nu_t / se])

    def cross_terms(
        self,
        q: Float[Array, " nvar *pts"],
        dq: Float[Array, " nvar *pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, " nvar *pts"]:
        """Return zeros: the standard k-epsilon model has no gradient cross term.

        Parameters
        ----------
        q : Array
            ``(k, eps)`` on the leading axis.
        dq : Array
            Wall-normal derivatives (unused).
        d : Array
            Wall distance (unused).
        nu : Array
            Kinematic viscosity (unused).
        c : eqx.Module
            A ``KEpsilonCoefficients`` (unused).

        Returns
        -------
        Array
            Zeros of the shape and dtype of ``q``.
        """
        return jnp.zeros_like(q)

    def homogeneous_rates(self, q: Float[Array, " nvar"], c: eqx.Module) -> Float[Array, " nvar"]:
        """Return ``(-eps, -C_e2 eps^2 / k)``, evaluated as ``-C_e2 eps (eps / k)``.

        Parameters
        ----------
        q : Array
            ``(k, eps)`` at one point.
        c : eqx.Module
            A ``KEpsilonCoefficients``.

        Returns
        -------
        Array
            ``(dk/dt, deps/dt)`` in homogeneous isotropic decay.
        """
        c2 = _coeffs(c, q.dtype)[2]
        k, eps = q[0], q[1]
        return jnp.stack([-eps, -c2 * eps * (eps / k)])


def _coeffs(c: eqx.Module, dtype: jnp.dtype) -> tuple[Float[Array, ""], ...]:
    """Return ``(C_mu, C_e1, C_e2, sigma_k, sigma_e)`` cast to ``dtype``; raise TypeError for a foreign set."""
    if not isinstance(c, KEpsilonCoefficients):
        raise TypeError(f"KEpsilon needs KEpsilonCoefficients, got {type(c).__name__}")
    vals = (c.C_mu, c.C_e1, c.C_e2, c.sigma_k, c.sigma_e)
    return tuple(jnp.asarray(v, dtype) for v in vals)

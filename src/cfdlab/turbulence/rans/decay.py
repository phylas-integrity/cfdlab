"""Homogeneous isotropic decay of two-equation RANS closures (0D models; P10-C01, P10-C02).

Discretization: none in space. The state is ``s = (k, q2)`` with ``q2 = eps`` (k-epsilon) or ``omega``
(k-omega closures) at one point; with ``d = inf`` and no mean gradient the closure equations reduce to the ODE
``ds/dt = closure.homogeneous_rates(s, c)`` (contract docs/design/phase-10.md sections 3.2 and 3.3), advanced by
any ``AbstractTimeStepper`` (the registry rows use ``RK4``). Final models compose a closure (``KEpsilon``,
``KOmegaSST`` with ``blend = "outer"`` by default, ``KOmega2006``) with this 0D geometry; coefficients come from
``params["coeffs"]`` and are cast to the state's dtype.

Design order: exact ODE right-hand side; the time order is the stepper's (4 for the ``*.rk4`` rows).

AD modes: jvp, vjp_unrolled, vjp_checkpointed (the rates are smooth for ``k, q2 > 0``, in the state and in the
coefficient PyTree).

Invariants: positivity (``k, q2 > 0``: the exact solution decays as a power law and never reaches 0) and
dt_independence. Nothing is conserved, so ``conserved_totals`` is empty and conservation is not claimed.

Limitations: homogeneous decay only (no production, no rotation, ``f_beta = 1``). Spalart-Allmaras has no decay
model (every source carries ``1 / d``). ``max_stable_dt`` is the RK4 real-axis bound applied to the row-sum
norm of the rate Jacobian, a conservative bound for the real negative eigenvalues of the three closures.

References
----------
- Launder, B. E. and Spalding, D. B. (1974). The numerical computation of turbulent flows.
  doi:10.1016/0045-7825(74)90029-2
- Menter, F. R. (1994). Two-equation eddy-viscosity turbulence models for engineering applications.
  doi:10.2514/3.12149
- Wilcox, D. C. (2008). Formulation of the k-w turbulence model revisited. doi:10.2514/1.36541
- Pope, S. B. (2000). Turbulent Flows, section 10.4. doi:10.1017/CBO9780511840531
"""

import abc
import functools
from collections.abc import Callable
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Float, ScalarLike

from cfdlab.core.interfaces import AbstractModel, Case, Params, SolverEntry, SolverMetadata
from cfdlab.time.explicit import RK4
from cfdlab.turbulence.rans.base import AbstractRANSClosure
from cfdlab.turbulence.rans.k_epsilon import KEpsilon, KEpsilonCoefficients
from cfdlab.turbulence.rans.k_omega import KOmega2006, KOmega2006Coefficients
from cfdlab.turbulence.rans.k_omega_sst import KOmegaSST, SSTCoefficients

# No `from __future__ import annotations`: Equinox reads AbstractVar from evaluated annotations (section 2.1).

__all__ = [
    "DECAY_ROWS",
    "AbstractHomogeneousDecay",
    "KEpsilonDecay",
    "KOmega2006Decay",
    "SSTDecay",
    "make_decay",
]

RK4_REAL_BOUND = 2.78
"""RK4 real-axis stability interval ``[-2.785, 0]`` (Hairer and Wanner), rounded down."""
_RATE_FLOPS = 8
_RK4_STAGES = 4
_POPE = "10.1017/CBO9780511840531"


def _cast(c: eqx.Module, like: Array) -> eqx.Module:
    """Return the coefficient PyTree with every leaf cast to the dtype of ``like``."""
    return jax.tree.map(lambda a: jnp.asarray(a, like.dtype), c)


class AbstractHomogeneousDecay(AbstractModel[Float[Array, " 2"]]):
    """Homogeneous isotropic decay ``ds/dt = closure.homogeneous_rates(s, c)`` of a two-equation closure (abstract).

    Notes
    -----
    State ``s = (k, q2)``. k-epsilon: ``dk/dt = -eps``, ``deps/dt = -C_e2 eps^2 / k``; k-omega:
    ``dk/dt = -beta* k omega``, ``domega/dt = -beta omega^2``. Both have the power-law solution
    ``k(t) = k0 (1 + t / t0)^(-n)`` with ``n = exact_exponent(c)`` (``1 / (C_e2 - 1)`` or ``beta* / beta``) and
    ``t0 = n k0 / eps0`` or ``1 / (beta omega0)`` (Pope 2000, section 10.4).
    """

    closure: AbstractVar[AbstractRANSClosure]

    def explicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return ``closure.homogeneous_rates(s, params["coeffs"])``.

        Parameters
        ----------
        s : Array of shape (2,)
            ``(k, eps)`` or ``(k, omega)``.
        t : Scalar
            Time (unused; the system is autonomous).
        params : PyTree
            ``{"coeffs": coefficient set of the closure}``.

        Returns
        -------
        Array of shape (2,)
            Decay rates, in the dtype of ``s``.
        """
        return self.closure.homogeneous_rates(s, _cast(params["coeffs"], s))

    def implicit_rhs(self, s: Float[Array, " 2"], t: ScalarLike, params: Params) -> Float[Array, " 2"]:
        """Return zeros (fully explicit model).

        Parameters
        ----------
        s : Array of shape (2,)
            State.
        t : Scalar
            Time (unused).
        params : PyTree
            Unused.

        Returns
        -------
        Array of shape (2,)
            Zeros of the shape and dtype of ``s``.
        """
        return jnp.zeros_like(s)

    def max_stable_dt(self, s: Float[Array, " 2"], params: Params) -> Float[Array, ""]:
        """Return ``2.78 / ||J||_inf``, ``J`` the Jacobian of the rates at ``s``.

        Parameters
        ----------
        s : Array of shape (2,)
            State.
        params : PyTree
            ``{"coeffs": ...}``.

        Returns
        -------
        Array (0-d)
            Time-step bound in the dtype of ``s``.

        Notes
        -----
        The spectral radius is bounded by the row-sum norm, so ``dt |lambda| <= 2.78`` for every eigenvalue. The
        eigenvalues are real and negative: k-epsilon ``lambda = r (-C_e2 +- sqrt(C_e2^2 - C_e2))``, ``r = eps / k``
        (``C_e2 > 1``); k-omega ``-beta* omega`` and ``-2 beta omega`` (triangular Jacobian).
        """
        jac = jax.jacfwd(lambda x: self.explicit_rhs(x, 0.0, params))(s)
        return RK4_REAL_BOUND / jnp.max(jnp.sum(jnp.abs(jac), axis=1))

    def conserved_totals(self, s: Float[Array, " 2"]) -> Float[Array, " 0"]:
        """Return an empty array (no conservation claim).

        Parameters
        ----------
        s : Array of shape (2,)
            State.

        Returns
        -------
        Array of shape (0,)
            Empty, in the dtype of ``s``.
        """
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self) -> int:
        """Return ``4 * 8`` (RK4 stages times flops per rate evaluation).

        Returns
        -------
        int
            Flop count per step used for round-off bounds.
        """
        return _RK4_STAGES * _RATE_FLOPS

    def positive_parts(self, s: Float[Array, " 2"]) -> Float[Array, " 2"]:
        """Return ``(k, eps)`` or ``(k, omega)``, the parts that stay positive (``PositivityModel``).

        Parameters
        ----------
        s : Array of shape (2,)
            State.

        Returns
        -------
        Array of shape (2,)
            ``s`` itself (trailing axis ``npos = 2``).
        """
        return s

    @abc.abstractmethod
    def exact_exponent(self, c: eqx.Module) -> Float[Array, ""]:
        """Return the decay exponent ``n`` of ``k = k0 (1 + t / t0)^(-n)`` computed from ``c``.

        Parameters
        ----------
        c : eqx.Module
            Coefficient set of the closure.

        Returns
        -------
        Array (0-d)
            ``n``.
        """


def _decay_metadata(name: str, closure_doi: str) -> SolverMetadata:
    """Return the section 4 metadata of the decay row ``rans0d.decay.<name>.rk4``."""
    return SolverMetadata(
        key=f"rans0d.decay.{name}.rk4",
        family="rans",
        equations="rans0d",
        ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
        space_order=None,
        time_order=RK4.order,
        invariants=frozenset({"positivity", "dt_independence"}),
        dtypes_verified=frozenset({"float64"}),
        references=(closure_doi, _POPE),
    )


class KEpsilonDecay(AbstractHomogeneousDecay):
    """Final. Homogeneous decay of the standard k-epsilon model; row ``rans0d.decay.keps.rk4``.

    Parameters
    ----------
    closure : KEpsilon, optional
        The closure (default ``KEpsilon()``).

    Notes
    -----
    ``dk/dt = -eps``, ``deps/dt = -C_e2 eps^2 / k``; ``n = 1 / (C_e2 - 1)``, ``t0 = n k0 / eps0``.
    k-epsilon claims no ``limits`` (no laminar fixed point: ``k = 0`` with ``eps > 0`` drives ``k`` negative).
    """

    metadata: ClassVar[SolverMetadata] = _decay_metadata("keps", "10.1016/0045-7825(74)90029-2")
    closure: KEpsilon = KEpsilon()  # pyright: ignore[reportIncompatibleVariableOverride]  # why: Equinox AbstractVar admits a subtype; pyright treats it as invariant

    def exact_exponent(self, c: eqx.Module) -> Float[Array, ""]:
        """Return ``1 / (C_e2 - 1)``.

        Parameters
        ----------
        c : eqx.Module
            A ``KEpsilonCoefficients``.

        Returns
        -------
        Array (0-d)
            Decay exponent ``n``.

        Raises
        ------
        TypeError
            If ``c`` is not a ``KEpsilonCoefficients``.
        """
        if not isinstance(c, KEpsilonCoefficients):
            raise TypeError(f"KEpsilonDecay needs KEpsilonCoefficients, got {type(c).__name__}")
        return 1.0 / (c.C_e2 - 1.0)


class SSTDecay(AbstractHomogeneousDecay):
    """Final. Homogeneous decay of Menter's SST model; row ``rans0d.decay.sst.rk4`` (``blend = "outer"``).

    Parameters
    ----------
    closure : KOmegaSST, optional
        The closure (default ``KOmegaSST("outer")``; ``"inner"`` gives the ``beta_1`` decay, ``"wall"`` equals
        ``"outer"`` since ``d = inf`` gives ``F1 = 0``).

    Notes
    -----
    ``dk/dt = -beta* k omega``, ``domega/dt = -beta omega^2`` with ``beta = beta_1`` (inner) or ``beta_2``;
    ``n = beta* / beta``, ``t0 = 1 / (beta omega0)``.
    """

    metadata: ClassVar[SolverMetadata] = _decay_metadata("sst", "10.2514/3.12149")
    closure: KOmegaSST = KOmegaSST("outer")  # pyright: ignore[reportIncompatibleVariableOverride]  # why: Equinox AbstractVar admits a subtype; pyright treats it as invariant

    def exact_exponent(self, c: eqx.Module) -> Float[Array, ""]:
        """Return ``beta* / beta`` with ``beta = beta_1`` for ``blend = "inner"``, else ``beta_2``.

        Parameters
        ----------
        c : eqx.Module
            An ``SSTCoefficients``.

        Returns
        -------
        Array (0-d)
            Decay exponent ``n``.

        Raises
        ------
        TypeError
            If ``c`` is not an ``SSTCoefficients``.
        """
        if not isinstance(c, SSTCoefficients):
            raise TypeError(f"SSTDecay needs SSTCoefficients, got {type(c).__name__}")
        beta = c.beta_1 if self.closure.blend == "inner" else c.beta_2
        return c.beta_star / beta


class KOmega2006Decay(AbstractHomogeneousDecay):
    """Final. Homogeneous decay of the Wilcox (2006) k-omega model; row ``rans0d.decay.komega2006.rk4``.

    Parameters
    ----------
    closure : KOmega2006, optional
        The closure (default ``KOmega2006()``).

    Notes
    -----
    ``dk/dt = -beta* k omega``, ``domega/dt = -beta_0 omega^2`` (``f_beta = 1``, no rotation; the stress limiter
    and the ``sigma_d`` switch are inactive without shear); ``n = beta* / beta_0``.
    """

    metadata: ClassVar[SolverMetadata] = _decay_metadata("komega2006", "10.2514/1.36541")
    closure: KOmega2006 = KOmega2006()  # pyright: ignore[reportIncompatibleVariableOverride]  # why: Equinox AbstractVar admits a subtype; pyright treats it as invariant

    def exact_exponent(self, c: eqx.Module) -> Float[Array, ""]:
        """Return ``beta* / beta_0``.

        Parameters
        ----------
        c : eqx.Module
            A ``KOmega2006Coefficients``.

        Returns
        -------
        Array (0-d)
            Decay exponent ``n``.

        Raises
        ------
        TypeError
            If ``c`` is not a ``KOmega2006Coefficients``.
        """
        if not isinstance(c, KOmega2006Coefficients):
            raise TypeError(f"KOmega2006Decay needs KOmega2006Coefficients, got {type(c).__name__}")
        return c.beta_star / c.beta_0


_KINDS: dict[str, type[AbstractHomogeneousDecay]] = {
    "keps": KEpsilonDecay,
    "sst": SSTDecay,
    "komega2006": KOmega2006Decay,
}
_FACTORIES: dict[str, Callable[[], AbstractHomogeneousDecay]] = {
    "keps": KEpsilonDecay,
    "sst": SSTDecay,
    "komega2006": KOmega2006Decay,
}
_SMOKE_STATE0 = {"keps": (1.0, 1.0), "sst": (1.0, 1.0 / 0.09), "komega2006": (1.0, 1.0 / 0.09)}
_SMOKE_DT = 0.1  # amendment 12 (revised): dt 0.1, 10 steps (T = 1); dt 0.2 is pre-asymptotic for k-epsilon
_SMOKE_STEPS = 10


def make_decay(kind: str) -> AbstractHomogeneousDecay:
    """Return the decay model of a registry row (section 4 factory).

    Parameters
    ----------
    kind : {"keps", "sst", "komega2006"}
        Closure; ``"sst"`` uses ``KOmegaSST("outer")``.

    Returns
    -------
    AbstractHomogeneousDecay
        ``KEpsilonDecay()``, ``SSTDecay()`` or ``KOmega2006Decay()``.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three closures (Spalart-Allmaras has no homogeneous decay).
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {tuple(_KINDS)}, got {kind!r}")
    return _FACTORIES[kind]()


def _objective(s: Float[Array, " 2"]) -> Float[Array, ""]:
    """Return ``0.5 sum(s^2)``."""
    return 0.5 * jnp.sum(s**2)


def _smoke_case(kind: str) -> Case:
    """Return the section 4 smoke case: RK4, ``dt = 0.1``, 10 steps (amendment 12), default coefficients, float64."""
    model = make_decay(kind)
    return Case(
        model=model,
        stepper=RK4(),
        state0=jnp.asarray(_SMOKE_STATE0[kind], dtype=jnp.float64),
        params={"coeffs": model.closure.default_coefficients()},
        dt=_SMOKE_DT,
        n_steps=_SMOKE_STEPS,
        objective=_objective,
    )


DECAY_ROWS: tuple[SolverEntry, ...] = tuple(
    SolverEntry(
        metadata=cls.metadata,
        factory=functools.partial(make_decay, kind),
        smoke_case=functools.partial(_smoke_case, kind),
    )
    for kind, cls in _KINDS.items()
)
"""Registry rows ``rans0d.decay.{keps,sst,komega2006}.rk4`` (metadata is each class's ``ClassVar``)."""

"""Spectral LES models: ``RotationalNS3D`` plus an eddy-viscosity subgrid stress (rows ``les3d.*.etdrk4``).

Discretization
    The state is the velocity half spectrum ``s = rfftn(u)`` of the wrapped ``RotationalNS3D`` (``base``). The
    tendency is ``base.explicit_rhs(s) + P_L M div_hat(2 nu_t S)``: the input is masked by the base dealiasing rule
    ``M``, the gradient ``g = du_i / dx_j`` comes from ``velocity_gradient`` (spectral first derivatives, Nyquist
    zeroed), ``S = (g + g^T) / 2`` and ``nu_t`` are formed pointwise in physical space on the base grid, the stress
    ``2 nu_t S`` is transformed with ``rfftn``, differentiated spectrally (``sum_j i k_j``), masked by ``M`` and
    Leray projected. The filter width is the grid spacing ``Delta = max_d L_d / N_d``. ``implicit_rhs`` and the
    ETDRK4 linear part are the base viscous term ``-nu |k|^2``, exact in the exponential integrator.
Design order
    None (spectral). ``nu_t`` is not a polynomial of the resolved modes, so no dealiasing rule makes the SGS
    product exact: its aliasing error is part of the model (documented limitation).
AD modes
    ``jvp``, ``vjp_unrolled`` and ``vjp_checkpointed`` through ``cfdlab.time.integrate`` (pure ``jnp``). The
    coefficient sets ``params["coeffs"]`` are arrays, so ``jax.grad`` reaches ``C_s`` and ``C_w``. Not differentiable
    (no derivative claimed): Smagorinsky at ``S = 0``, WALE at ``g = 0``, and the dynamic clip ``max(C_s^2, 0)``
    at its tie. On the smoke run (Phase 10 amendment 18) ``<LM> / <MM>`` is positive (+1.450e-3 to +2.559e-3,
    measured in tests/unit/turbulence/les/test_models.py), so the clip is inactive, ``C_s^2`` is the Lilly ratio
    and the dynamic smoke run carries the SGS stress; its derivative is that of the positive branch, away from the
    tie.
Invariants
    ``conservation``: the SGS term is a Fourier divergence, so its ``k = 0`` mode is exactly 0 and the mean momentum
    (``base.conserved_totals``) is conserved as in the base model. ``limits`` (Smagorinsky, WALE): ``C_s = 0`` or
    ``C_w = 0`` gives ``nu_t = 0`` exactly and the tendency equals the base tendency bitwise (``LimitSpec`` with a
    ``params_override``, Phase 10 amendment 1). Energy: ``<u, F_LES(u)> = <u, F_base(u)> - <2 nu_t S:S>``.
Limitations
    Periodic cubes; constant-coefficient Smagorinsky dissipates in laminar and transitional regions; the dynamic
    coefficient is one volume-averaged, clipped value (no backscatter); ``max_stable_dt`` combines the base
    advective bound with an explicit SGS diffusion bound. Coefficients come from ``params["coeffs"]`` (Phase 10
    amendments 5 and 6): the Smagorinsky default ``C_s = 0.17`` is a conventional value without a verified source;
    ``C_w = 0.5`` is the value of Nicoud and Ducros (1999), section 3.1.

References
----------
- J. Smagorinsky, General circulation experiments with the primitive equations, Mon. Weather Rev. 91, 99-164,
  1963, doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2.
- F. Nicoud, F. Ducros, Subgrid-scale stress modelling based on the square of the velocity gradient tensor, Flow
  Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
- M. Germano, U. Piomelli, P. Moin, W. H. Cabot, A dynamic subgrid-scale eddy viscosity model, Phys. Fluids A 3,
  1760-1765, 1991, doi:10.1063/1.857955.
- D. K. Lilly, A proposed modification of the Germano subgrid-scale closure method, Phys. Fluids A 4, 633-635,
  1992, doi:10.1063/1.858280.
- S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
"""

import abc
import math
from typing import Any, ClassVar

import jax.numpy as jnp
from equinox import AbstractVar
from jaxtyping import Array, Complex, Float, Scalar, ScalarLike

from cfdlab.core.interfaces import AbstractModel, ADMode, Case, Params, SolverMetadata
from cfdlab.spectral.cases import random_velocity3d
from cfdlab.spectral.fourier import FourierGrid, fourier_derivative, to_spectral
from cfdlab.spectral.ns3d import RotationalNS3D, leray_project
from cfdlab.testing.invariants import LimitSpec
from cfdlab.time.exponential import ETDRK4, DiagonalLinearOperator
from cfdlab.turbulence.diagnostics import kinetic_energy
from cfdlab.turbulence.les.base import strain_rate, velocity_gradient
from cfdlab.turbulence.les.dynamic import DynamicSmagorinsky
from cfdlab.turbulence.les.smagorinsky import Smagorinsky, SmagorinskyCoefficients
from cfdlab.turbulence.les.wale import WALE, WALECoefficients

__all__ = ["WALELES3D", "AbstractSpectralLES", "DynamicLES3D", "SmagorinskyLES3D"]

_AD_MODES: frozenset[ADMode] = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
_CLAIMS_COEF = frozenset({"conservation", "limits"})
_SMAGORINSKY = "10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2"
_NICOUD = "10.1023/A:1009995426001"
_GERMANO = "10.1063/1.857955"
_LILLY = "10.1063/1.858280"
_POPE = "10.1017/CBO9780511840531"
_E = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_ETDRK4_ORDER = 4
# limit spec of the coefficient rows (contract section 4 smoke data): R3(7, 2, 2, mean), ETDRK4(16, 1)
_LIMIT_SEED, _LIMIT_K0, _LIMIT_AMP = 7, 2, 2.0
_LIMIT_MEAN = (0.3, -0.2, 0.1)
_LIMIT_DT, _LIMIT_STEPS = 0.02, 4


def _metadata(key: str, invariants: frozenset[str], references: tuple[str, ...]) -> SolverMetadata:
    return SolverMetadata(
        key=key,
        family="les",
        equations="les3d",
        ad_modes=_AD_MODES,
        space_order=None,
        time_order=_ETDRK4_ORDER,
        invariants=invariants,
        dtypes_verified=frozenset({"float64"}),
        references=references,
    )


class AbstractSpectralLES(AbstractModel[Complex[Array, "3 nx ny mz"]]):
    """Abstract spectral LES: ``u_t = P_L(u x omega) + nu Lap u + P_L M div(2 nu_t S)`` on a ``RotationalNS3D``.

    Final subclasses implement ``_nu_t`` (the eddy viscosity from the gradient) and ``limits`` (the ``C -> 0``
    limit where the coefficient is a parameter, empty otherwise).

    Notes
    -----
    The SGS stress of an eddy-viscosity model is ``tau_ij^d = -2 nu_t S_ij`` (Smagorinsky 1963; Pope 2000,
    section 13.4), so the filtered momentum equation gains ``-d tau_ij / dx_j = d (2 nu_t S_ij) / dx_j``. See the
    module docstring for the discretization.

    References
    ----------
    - S. B. Pope, Turbulent Flows, Cambridge University Press, 2000, doi:10.1017/CBO9780511840531.
    """

    base: AbstractVar[RotationalNS3D]

    @property
    def delta(self) -> float:
        """Filter width ``Delta = max_d L_d / N_d`` (the grid spacing)."""
        grid = self.base.grid
        return max(length / n for length, n in zip(grid.lengths(), grid.shape, strict=True))

    @abc.abstractmethod
    def _nu_t(self, g: Float[Array, "3 3 nx ny nz"], s: Complex[Array, "3 nx ny mz"], params: Params) -> Array:
        """Eddy viscosity on the physical grid from the gradient ``g`` of the masked state ``s``."""

    def _masked(self, s: Complex[Array, "3 nx ny mz"]) -> Complex[Array, "3 nx ny mz"]:
        grid = self.base.grid
        return jnp.where(self.base.dealias.mask(grid), s, jnp.zeros_like(s))

    def _strain_and_nu_t(self, s: Complex[Array, "3 nx ny mz"], params: Params) -> tuple[Array, Array]:
        sm = self._masked(s)
        g = velocity_gradient(sm, self.base.grid)
        return strain_rate(g), self._nu_t(g, sm, params)

    def eddy_viscosity(self, s: Complex[Array, "3 nx ny mz"], params: Params) -> Float[Array, "nx ny nz"]:
        """Return the eddy viscosity ``nu_t`` at the nodes of the base grid.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum (masked by the base rule before use).
        params : dict
            Parameters; ``params["coeffs"]`` holds the coefficient set of the Smagorinsky and WALE rows.

        Returns
        -------
        Array of shape ``grid.shape``
            ``nu_t >= 0`` in the real dtype of ``s``.
        """
        return self._strain_and_nu_t(s, params)[1]

    def linear_part(self) -> DiagonalLinearOperator:
        """Return the base linear part ``L = -nu |k|^2`` (for ``ETDRK4``).

        Returns
        -------
        DiagonalLinearOperator
            The base model's operator.
        """
        return self.base.linear_part()

    def _sgs_tendency(self, s: Complex[Array, "3 nx ny mz"], params: Params) -> Complex[Array, "3 nx ny mz"]:
        """SGS tendency ``P_L M div_hat(2 nu_t S)``: ``(div_hat T)_i = sum_j i k_j T_hat_ij``, ``T = 2 nu_t S``."""
        grid = self.base.grid
        st, nu_t = self._strain_and_nu_t(s, params)
        tau_hat = to_spectral(2.0 * nu_t[None, None] * st, grid)
        div = fourier_derivative(tau_hat[:, 0], grid, _E[0])
        div = div + fourier_derivative(tau_hat[:, 1], grid, _E[1])
        div = div + fourier_derivative(tau_hat[:, 2], grid, _E[2])
        div = jnp.where(self.base.dealias.mask(grid), div, jnp.zeros_like(div))
        return leray_project(div.astype(s.dtype), grid)

    def explicit_rhs(
        self, s: Complex[Array, "3 nx ny mz"], t: ScalarLike, params: Params
    ) -> Complex[Array, "3 nx ny mz"]:
        """Return ``base.explicit_rhs(s) + P_L M div_hat(2 nu_t S)``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : dict
            Parameters (see ``eddy_viscosity``).

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Nonlinear plus SGS tendency (solenoidal).
        """
        return self.base.explicit_rhs(s, t, params) + self._sgs_tendency(s, params)

    def implicit_rhs(
        self, s: Complex[Array, "3 nx ny mz"], t: ScalarLike, params: Params
    ) -> Complex[Array, "3 nx ny mz"]:
        """Return the base viscous tendency ``-nu |k|^2 s`` (exact linear part of ETDRK4).

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        t : ScalarLike
            Time (unused).
        params : dict
            Unused.

        Returns
        -------
        Complex array of the shape and dtype of ``s``
            Viscous tendency.
        """
        return self.base.implicit_rhs(s, t, params)

    def sgs_dissipation(self, s: Complex[Array, "3 nx ny mz"], params: Params) -> Float[Array, ""]:
        """Return the SGS dissipation ``<2 nu_t S_ij S_ij>`` (mean over the nodes).

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        params : dict
            Parameters (see ``eddy_viscosity``).

        Returns
        -------
        Array of shape ``()``
            ``>= 0`` in the real dtype of ``s``; equals ``<u, F_base(u)> - <u, F_LES(u)>`` (Parseval).
        """
        st, nu_t = self._strain_and_nu_t(s, params)
        return jnp.mean(2.0 * nu_t * jnp.sum(st * st, axis=(0, 1)))

    def max_stable_dt(self, s: Complex[Array, "3 nx ny mz"], params: Params) -> Scalar:
        """Return ``1 / (1 / dt_adv + max(nu_t) sum_d kmax_d^2)``, ``dt_adv`` the base advective bound.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.
        params : dict
            Parameters (see ``eddy_viscosity``).

        Returns
        -------
        Scalar
            Explicit time-step bound (``inf`` at rest).
        """
        grid = self.base.grid
        kmax = sum(
            (2.0 * math.pi * k / length) ** 2
            for k, length in zip(self.base.dealias.cutoff(grid), grid.lengths(), strict=True)
        )
        rate = 1.0 / self.base.max_stable_dt(s, params) + jnp.max(self.eddy_viscosity(s, params)) * kmax
        return 1.0 / rate

    def conserved_totals(self, s: Complex[Array, "3 nx ny mz"]) -> Float[Array, " 3"]:
        """Return the base mean momentum ``Re s[:, 0, 0, 0] / prod(N)``.

        Parameters
        ----------
        s : Complex array of shape ``(3, *grid.spectral_shape())``
            Velocity spectrum.

        Returns
        -------
        Array of shape (3,)
            Domain means of the velocity components.
        """
        return self.base.conserved_totals(s)

    def ops_per_step(self) -> int:
        """Return ``base.ops_per_step() + 4 ceil(log2 N) + 60`` (gradient and stress FFT chains, pointwise model).

        Returns
        -------
        int
            Operation count for round-off tolerances.
        """
        return self.base.ops_per_step() + 4 * math.ceil(math.log2(max(self.base.grid.shape))) + 60

    @abc.abstractmethod
    def limits(self) -> tuple[LimitSpec, ...]:
        """Return the model's coefficient limits (``LimitModel``, contract section 7.1)."""

    def _limit(self, name: str, zero: Any) -> tuple[LimitSpec, ...]:
        """``C -> 0`` limit: full run with ``params["coeffs"] = zero``, reduced the base model, identity projection."""
        grid = self.base.grid
        s0 = random_velocity3d(grid, seed=_LIMIT_SEED, k0=_LIMIT_K0, amp=_LIMIT_AMP, mean=_LIMIT_MEAN)
        stepper = ETDRK4(linear=self.base.linear_part(), n_points=16, radius=1.0)
        reduced = Case(self.base, stepper, s0, {}, _LIMIT_DT, _LIMIT_STEPS, _energy_objective(grid))

        def override(params: Params) -> Params:
            return {**params, "coeffs": zero}

        return (LimitSpec(name, s0, reduced, _identity, self.base.ops_per_step(), override),)


def _identity(s: Any) -> Any:
    return s


def _energy_objective(grid: FourierGrid) -> Any:
    def objective(s: Complex[Array, "3 nx ny mz"]) -> Float[Array, ""]:
        return kinetic_energy(s, grid)

    return objective


def _coeffs(params: Params, cls: type, key: str) -> Any:
    if not isinstance(params, dict) or "coeffs" not in params:
        raise ValueError(f"{key}: params['coeffs'] (a {cls.__name__}) is required; the row takes it from the case")
    return params["coeffs"]  # pyright: ignore[reportUnknownVariableType]  # why: Params is an untyped PyTree


class SmagorinskyLES3D(AbstractSpectralLES):
    """Final. Smagorinsky LES ``nu_t = (C_s Delta)^2 |S|``, row ``les3d.smagorinsky.etdrk4``.

    Parameters
    ----------
    base : RotationalNS3D
        The resolved model (grid, dealiasing rule, viscosity).

    Notes
    -----
    ``C_s`` is ``params["coeffs"].c_s`` (a ``SmagorinskyCoefficients``); the smoke case uses the conventional
    ``0.17`` with no numerical claim (Phase 10 amendment 6). Limit ``C_s = 0``: the base model.

    References
    ----------
    - J. Smagorinsky, Mon. Weather Rev. 91, 99-164, 1963, doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2.
    """

    metadata: ClassVar[SolverMetadata] = _metadata("les3d.smagorinsky.etdrk4", _CLAIMS_COEF, (_SMAGORINSKY, _POPE))
    base: RotationalNS3D

    def _nu_t(self, g: Float[Array, "3 3 nx ny nz"], s: Complex[Array, "3 nx ny mz"], params: Params) -> Array:
        c = _coeffs(params, SmagorinskyCoefficients, self.metadata.key)
        return Smagorinsky()(g, self.delta, c)

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return the ``C_s -> 0`` limit (the base ``RotationalNS3D`` row's model on the same grid).

        Returns
        -------
        tuple of LimitSpec
            One spec: smoke state, ``params["coeffs"] = SmagorinskyCoefficients(0)``, identity projection,
            ``n_ops = base.ops_per_step()``.
        """
        return self._limit("C_s -> 0 (no model)", SmagorinskyCoefficients(c_s=jnp.zeros(())))


class WALELES3D(AbstractSpectralLES):
    """Final. WALE LES (Nicoud and Ducros 1999), row ``les3d.wale.etdrk4``.

    Parameters
    ----------
    base : RotationalNS3D
        The resolved model.

    Notes
    -----
    ``nu_t = (C_w Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))`` with ``C_w = params["coeffs"].C_w`` (a
    ``WALECoefficients``; smoke value 0.5, Nicoud and Ducros 1999 section 3.1). Limit ``C_w = 0``: the base model.

    References
    ----------
    - F. Nicoud, F. Ducros, Flow Turbul. Combust. 62, 183-200, 1999, doi:10.1023/A:1009995426001.
    """

    metadata: ClassVar[SolverMetadata] = _metadata("les3d.wale.etdrk4", _CLAIMS_COEF, (_NICOUD, _POPE))
    base: RotationalNS3D

    def _nu_t(self, g: Float[Array, "3 3 nx ny nz"], s: Complex[Array, "3 nx ny mz"], params: Params) -> Array:
        c = _coeffs(params, WALECoefficients, self.metadata.key)
        return WALE()(g, self.delta, c)

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return the ``C_w -> 0`` limit (the base ``RotationalNS3D`` row's model on the same grid).

        Returns
        -------
        tuple of LimitSpec
            One spec: smoke state, ``params["coeffs"] = WALECoefficients(0)``, identity projection,
            ``n_ops = base.ops_per_step()``.
        """
        return self._limit("C_w -> 0 (no model)", WALECoefficients(C_w=jnp.zeros(())))


class DynamicLES3D(AbstractSpectralLES):
    """Final. Dynamic Smagorinsky LES (Germano et al. 1991, Lilly 1992), row ``les3d.dynamic.etdrk4``.

    Parameters
    ----------
    base : RotationalNS3D
        The resolved model.

    Notes
    -----
    ``nu_t = C_s^2 Delta^2 |S|`` with ``C_s^2 = max(<L_ij M_ij> / <M_ij M_ij>, 0)`` from the whole field
    (``DynamicSmagorinsky(Delta).coefficient``, test filter ``GaussianFilter(2 Delta)``). No coefficient parameter,
    so no ``limits`` claim; no derivative is claimed at the clip tie.

    References
    ----------
    - M. Germano et al., Phys. Fluids A 3, 1760-1765, 1991, doi:10.1063/1.857955.
    - D. K. Lilly, Phys. Fluids A 4, 633-635, 1992, doi:10.1063/1.858280.
    """

    metadata: ClassVar[SolverMetadata] = _metadata(
        "les3d.dynamic.etdrk4", frozenset({"conservation"}), (_GERMANO, _LILLY)
    )
    base: RotationalNS3D

    def _nu_t(self, g: Float[Array, "3 3 nx ny nz"], s: Complex[Array, "3 nx ny mz"], params: Params) -> Array:
        c2 = DynamicSmagorinsky(self.delta).coefficient(s, self.base.grid)
        unit = SmagorinskyCoefficients(c_s=jnp.ones((), g.dtype))
        return c2 * Smagorinsky()(g, self.delta, unit)

    def limits(self) -> tuple[LimitSpec, ...]:
        """Return ``()``: the dynamic row has no coefficient parameter, so no limit.

        Returns
        -------
        tuple
            Empty.
        """
        return ()
